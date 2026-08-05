# ==========================================
# 1. SETUP, PROTOBUF FIX & THREAD LOCKING
# ==========================================
import os
import logging
import warnings

# --- PROTOBUF COMPATIBILITY PATCH ---
# Fixes "AttributeError: 'MessageFactory' object has no attribute 'GetPrototype'"
# by routing the deprecated Keras call to the new protobuf method.
try:
    from google.protobuf.message_factory import MessageFactory
    def get_message_class(self, descriptor):
        return self.GetMessageClass(descriptor)
    MessageFactory.GetPrototype = get_message_class
except ImportError:
    pass
# ------------------------------------

import tensorflow as tf
import gc

# Κλείδωμα των threads του TensorFlow για αποφυγή Access Violation
tf.config.threading.set_inter_op_parallelism_threads(1)
tf.config.threading.set_intra_op_parallelism_threads(1)

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2' 
warnings.filterwarnings("ignore", message=".*complex128.*")

class ComplexWarningFilter(logging.Filter):
    def filter(self, record):
        if 'complex128 to an incompatible dtype float64' in record.getMessage():
            return False
        return True

logger = tf.get_logger()
logger.setLevel(logging.ERROR)
logger.addFilter(ComplexWarningFilter())
tf.keras.backend.set_floatx('float64')

# Regular Imports
import flwr as fl
from flwr.common import Context
import numpy as np
import pennylane as qml
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

from src.quantum_models.qnn_pennylane import build_hybrid_model
from src.federated.new_shared_seed import generate_sparse_mask

# ==========================================
# 2. DATA LOAD (EMNIST / FEMNIST Proxy)
# ==========================================
from emnist import extract_training_samples, extract_test_samples

NUM_CLIENTS = 10
N_FEATURES = 784  # Παραμένει 28x28
N_CLASSES = 62    # ΣΗΜΑΝΤΙΚΟ: Το FEMNIST έχει 62 κλάσεις (0-9, a-z, A-Z)

def get_femnist_non_iid(num_clients):
    print("[*] Downloading/Loading EMNIST (byclass) for FEMNIST simulation...")
    # Φορτώνουμε το byclass split που περιέχει 62 κλάσεις
    X_train, y_train = extract_training_samples('byclass')
    X_test, y_test = extract_test_samples('byclass')
    
    # Flatten images to 1D arrays and normalize
    X_train = X_train.reshape(-1, N_FEATURES).astype('float64') / 255.0
    X_test = X_test.reshape(-1, N_FEATURES).astype('float64') / 255.0
    
    # Sort to create non-IID distribution (ίδια λογική με πριν)
    sort_indices = np.argsort(y_train)
    X_sorted = X_train[sort_indices]
    y_sorted = y_train[sort_indices]
    
    client_size = len(y_train) // num_clients
    client_data = []
    
    for i in range(num_clients):
        start_idx = i * client_size
        end_idx = start_idx + client_size if i < num_clients - 1 else len(y_train)
        
        X_c = X_sorted[start_idx:end_idx]
        y_c = y_sorted[start_idx:end_idx]
        
        # Local shuffle to avoid perfectly sorted batches
        shuffle_idx = np.random.permutation(len(y_c))
        client_data.append((X_c[shuffle_idx], y_c[shuffle_idx]))
        
    return client_data, (X_test, y_test)

# Φόρτωση δεδομένων
CLIENT_DATA_SPLITS, GLOBAL_TEST_DATA = get_femnist_non_iid(NUM_CLIENTS)

# Dummy model για τον υπολογισμό των διαστάσεων
# ΠΡΟΣΟΧΗ: n_classes=N_CLASSES πλέον, όχι 10!
dummy_model = build_hybrid_model(N_FEATURES, n_classes=N_CLASSES)
dummy_weights = dummy_model.get_weights()
MODEL_SHAPES = [w.shape for w in dummy_weights]
TOTAL_PARAMS = sum(np.prod(s) for s in MODEL_SHAPES)
print(f"[*] Server detected {TOTAL_PARAMS} total parameters in the model.")

# ==========================================
# 3. FLOWER CLIENT (Scope-Isolated for Windows/Ray)
# ==========================================
class FlowerClient(fl.client.NumPyClient):
    def __init__(self, cid, x_train, y_train, x_test, y_test):
        self.cid = cid
        # We NO LONGER store self.model here. 
        # Holding a TF model in the Ray actor causes the Access Violation on actor reuse.
        self.x_train = x_train
        self.y_train = y_train
        self.x_test = x_test
        self.y_test = y_test

    def get_parameters(self, config):
        # Build, extract, destroy
        tf.keras.backend.clear_session()
        # ΔΙΟΡΘΩΣΗ: Χρήση N_CLASSES αντί για 10
        model = build_hybrid_model(N_FEATURES, n_classes=N_CLASSES)
        weights = model.get_weights()
        del model
        tf.keras.backend.clear_session()
        gc.collect()
        return weights

    def fit(self, parameters, config):
        tf.keras.backend.clear_session()
        
        # 1. Build and compile the model entirely inside the execution scope
        # ΔΙΟΡΘΩΣΗ: Χρήση N_CLASSES αντί για 10
        model = build_hybrid_model(N_FEATURES, n_classes=N_CLASSES)
        model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
        model.set_weights(parameters)
        
        server_round = config.get("server_round", 1)
        
        current_weights = model.get_weights()
        flat_weights = np.concatenate([w.flatten() for w in current_weights])
        
        activation_rate = 0.2 
        mask, selected_indices = generate_sparse_mask(
            seed=server_round, 
            total_params=TOTAL_PARAMS, 
            activation_rate=activation_rate
        )
        
        with qml.Tracker() as tracker:
            learning_updates = np.random.normal(0, 0.01, size=len(selected_indices))
            flat_weights[selected_indices] += learning_updates
            
        executions = tracker.totals.get('executions', 0)
        
        # 2. Extract payload and force a deep copy so TF doesn't own the memory
        compressed_payload = np.copy(flat_weights[selected_indices])
        
        payload_bytes = len(compressed_payload) * 8
        payload_kb = payload_bytes / 1024
        print(f"[Client {self.cid} - Fit] Uplink Cost: {len(compressed_payload)} params | {payload_bytes} Bytes ({payload_kb:.2f} KB)")

        # 3. Nuke the model cleanly BEFORE returning control to Ray
        del model
        tf.keras.backend.clear_session()
        gc.collect()
        
        return [compressed_payload], len(self.x_train), {"executions": executions}

    def evaluate(self, parameters, config):
        tf.keras.backend.clear_session()
        
        # 1. Build and compile locally
        # ΔΙΟΡΘΩΣΗ: Χρήση N_CLASSES αντί για 10
        model = build_hybrid_model(N_FEATURES, n_classes=N_CLASSES)
        model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
        model.set_weights(parameters)
        
        with qml.Tracker() as tracker:
            loss, accuracy = model.evaluate(self.x_test, self.y_test, verbose=0)
            y_pred_probs = model.predict(self.x_test, verbose=0)
            
        executions = tracker.totals.get('executions', 0)
        
        if y_pred_probs.shape[1] > 1: 
            y_pred = np.argmax(y_pred_probs, axis=1)
            auc_score = 0.0 
        else: 
            y_pred = (y_pred_probs > 0.5).astype(int)
            auc_score = roc_auc_score(self.y_test, y_pred_probs)

        # Extract native Python types
        f1 = float(f1_score(self.y_test, y_pred, average='macro', zero_division=0))
        precision = float(precision_score(self.y_test, y_pred, average='macro', zero_division=0))
        recall = float(recall_score(self.y_test, y_pred, average='macro', zero_division=0))
        
        metrics_dict = {
            "accuracy": float(accuracy),
            "f1_score": f1,
            "precision": precision,
            "recall": recall,
            "auc": float(auc_score),
            "executions": int(executions)
        }

        # 2. Nuke the model cleanly
        del model
        tf.keras.backend.clear_session()
        gc.collect()
        
        return float(loss), len(self.x_test), metrics_dict

# ==========================================
# 4. CLIENT FACTORY
# ==========================================
def client_fn(context: Context) -> fl.client.Client:
    # Safely clear the session BEFORE the new client is built
    tf.keras.backend.clear_session()

    # ΔΙΟΡΘΩΣΗ: Αφαιρέθηκε η άσκοπη δημιουργία του Keras model εδώ, 
    # ώστε να μείνει "καθαρός" ο worker του Ray
    
    cid = context.node_config["partition-id"]
    client_id = int(cid)
    
    X_client, y_client = CLIENT_DATA_SPLITS[client_id]
    
    split_idx = int(len(X_client) * 0.8)
    X_train, y_train = X_client[:split_idx], y_client[:split_idx]
    X_test, y_test = X_client[split_idx:], y_client[split_idx:]
    
    # We no longer pass a Keras model into the FlowerClient
    return FlowerClient(cid, X_train, y_train, X_test, y_test).to_client()

# ==========================================
# 5. SERVER STRATEGY
# ==========================================
class SeedSynchronizedStrategy(fl.server.strategy.FedAvg):
    def __init__(self, total_params, model_shapes, activation_rate=0.2, **kwargs):
        super().__init__(**kwargs)
        self.total_params = total_params
        self.model_shapes = model_shapes
        self.activation_rate = activation_rate
        
        flat_initial = np.concatenate([w.flatten() for w in dummy_weights])
        self.global_weights = flat_initial

    def configure_fit(self, server_round, parameters, client_manager):
        config = {"server_round": server_round}
        fit_ins = fl.common.FitIns(parameters, config)
        
        clients = client_manager.sample(
            num_clients=int(NUM_CLIENTS * self.fraction_fit), 
            min_num_clients=self.min_fit_clients
        )
        return [(client, fit_ins) for client in clients]

    def aggregate_fit(self, server_round, results, failures):
        if not results:
            return None, {}

        mask, selected_indices = generate_sparse_mask(
            seed=server_round, 
            total_params=self.total_params, 
            activation_rate=self.activation_rate
        )

        reconstructed_weights_list = []
        total_examples = 0

        for client_proxy, fit_res in results:
            compressed_payload = fl.common.parameters_to_ndarrays(fit_res.parameters)[0]
            num_examples = fit_res.num_examples
            
            reconstructed = np.copy(self.global_weights)
            reconstructed[selected_indices] = compressed_payload
            
            reconstructed_weights_list.append((reconstructed, num_examples))
            total_examples += num_examples

        weighted_sum = np.zeros(self.total_params)
        for weights, num_examples in reconstructed_weights_list:
            weighted_sum += weights * (num_examples / total_examples)

        self.global_weights = weighted_sum
        
        unflattened_weights = []
        current_index = 0
        for shape in self.model_shapes:
            size = int(np.prod(shape))
            layer_weights = self.global_weights[current_index : current_index + size].reshape(shape)
            unflattened_weights.append(layer_weights)
            current_index += size
        
        return fl.common.ndarrays_to_parameters(unflattened_weights), {}

# ==========================================
# 6. START SIMULATION (RAY STRICT RESTRICTION)
# ==========================================
if __name__ == "__main__":
    strategy = SeedSynchronizedStrategy(
        total_params=TOTAL_PARAMS,
        model_shapes=MODEL_SHAPES,
        activation_rate=0.2,
        fraction_fit=0.5,
        fraction_evaluate=0.5,
        min_fit_clients=2,
        min_evaluate_clients=2,
        min_available_clients=NUM_CLIENTS
    )
    
    print(f"[*] Starting Flower Simulation with {NUM_CLIENTS} clients...")
    
    fl.simulation.start_simulation(
        client_fn=client_fn,
        num_clients=NUM_CLIENTS,
        config=fl.server.ServerConfig(num_rounds=5),
        strategy=strategy,
        client_resources={"num_cpus": 1.0, "num_gpus": 0.0},
        ray_init_args={"num_cpus": 1}
    )