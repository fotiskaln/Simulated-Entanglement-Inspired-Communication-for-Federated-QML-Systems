# ==========================================
# 1. SETUP, PROTOBUF FIX & THREAD LOCKING
# ==========================================
import os
import logging
import warnings

# --- PROTOBUF COMPATIBILITY PATCH ---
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
import multiprocessing

# Lock TensorFlow threads to prevent Access Violation during Ray actor reuse
tf.config.threading.set_inter_op_parallelism_threads(1)
tf.config.threading.set_intra_op_parallelism_threads(1)

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2' 
warnings.filterwarnings("ignore", message=".*complex128.*")

class ComplexWarningFilter(logging.Filter):
    def filter(self, record):
        return 'complex128 to an incompatible dtype float64' not in record.getMessage()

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
from flwr_datasets import FederatedDataset

# Κάνουμε import το μοντέλο από το lightning implementation
from src.quantum_models.qnn_lightningpennylane import build_hybrid_model
from src.federated.new_shared_seed import generate_sparse_mask

# ==========================================
# 2. DATA LOAD & CONSTANTS
# ==========================================
NUM_CLIENTS = 10
N_FEATURES = 784  # 28x28 pixels
NUM_CLASSES = 62  # FEMNIST has 62 classes (10 digits + 52 letters)

print("[*] Downloading/Loading FEMNIST via flwr_datasets...")
fds = FederatedDataset(dataset="flwrlabs/femnist", partitioners={"train": NUM_CLIENTS})

# Dummy model for shapes
dummy_model = build_hybrid_model(N_FEATURES, n_classes=NUM_CLASSES)
dummy_weights = dummy_model.get_weights()
MODEL_SHAPES = [w.shape for w in dummy_weights]
TOTAL_PARAMS = sum(np.prod(s) for s in MODEL_SHAPES)
print(f"[*] Server detected {TOTAL_PARAMS} total parameters in the hybrid model.")

# Clean up initial temporary dummy model
del dummy_model
tf.keras.backend.clear_session()
gc.collect()

# ==========================================
# 3. METRICS AGGREGATION FUNCTION (SERVER)
# ==========================================
def aggregate_metrics(metrics):
    if not metrics:
        return {}
    
    total_examples = sum([num_examples for num_examples, _ in metrics])
    agg_metrics = {}
    
    for key in metrics[0][1].keys():
        valid_metrics = [(num, m[key]) for num, m in metrics if not np.isnan(m[key])]
        if not valid_metrics:
            agg_metrics[key] = np.nan
            continue
            
        valid_total = sum([num for num, _ in valid_metrics])
        agg_metrics[key] = sum([val * num for num, val in valid_metrics]) / valid_total
        
    return agg_metrics

# ==========================================
# 4. FLOWER CLIENT (Persistent Graph Instance)
# ==========================================
class FlowerClient(fl.client.NumPyClient):
    def __init__(self, cid, x_train, y_train, x_test, y_test):
        self.cid = cid
        self.x_train = x_train
        self.y_train = y_train
        self.x_test = x_test
        self.y_test = y_test
        
        self.model = build_hybrid_model(N_FEATURES, n_classes=NUM_CLASSES)

    def get_parameters(self, config):
        return self.model.get_weights()

    def fit(self, parameters, config):
        try:
            self.model.set_weights(parameters)
            
            server_round = config.get("server_round", 1)
            activation_rate = config.get("activation_rate", 1.0) 
            
            mask, selected_indices = generate_sparse_mask(
                seed=server_round, 
                total_params=TOTAL_PARAMS, 
                activation_rate=activation_rate
            )
            
            optimizer = tf.keras.optimizers.Adam(learning_rate=0.01)
            loss_fn = tf.keras.losses.SparseCategoricalCrossentropy()
            
            batch_size = 2 # Μπορείτε να το αυξήσετε αν η RAM είναι ΟΚ
            dataset = tf.data.Dataset.from_tensor_slices((self.x_train, self.y_train)).batch(batch_size)
            
            with qml.Tracker() as tracker:
                for x_batch, y_batch in dataset:
                    with tf.GradientTape() as tape:
                        logits = self.model(x_batch, training=True)
                        loss_value = loss_fn(y_batch, logits)
                    
                    grads = tape.gradient(loss_value, self.model.trainable_weights)
                    
                    sparse_grads = []
                    current_idx = 0
                    
                    for grad, weight in zip(grads, self.model.trainable_weights):
                        flat_size = np.prod(weight.shape)
                        
                        if grad is None:
                            sparse_grads.append(None)
                            current_idx += flat_size
                            continue
                            
                        layer_mask_1d = mask[current_idx : current_idx + flat_size]
                        layer_mask = tf.reshape(tf.constant(layer_mask_1d, dtype=grad.dtype), weight.shape)
                        
                        sparse_grads.append(grad * layer_mask)
                        current_idx += flat_size
                        
                    optimizer.apply_gradients(zip(sparse_grads, self.model.trainable_weights))
                    
            executions = tracker.totals.get('executions', 0)
            
            trained_weights = self.model.get_weights()
            flat_trained_weights = np.concatenate([w.flatten() for w in trained_weights])
            compressed_payload = np.copy(flat_trained_weights[selected_indices])
            
            payload_bytes = len(compressed_payload) * 8
            payload_kb = payload_bytes / 1024
            print(f"[Client {self.cid} - Fit] Uplink Cost: {len(compressed_payload)} params | {payload_kb:.2f} KB")

            return [compressed_payload], len(self.x_train), {"executions": float(executions)}
            
        except Exception as e:
            import traceback
            print(f"\n!!! CLIENT {self.cid} CRASHED !!!")
            print(traceback.format_exc())
            
            # Επιστρέφουμε num_examples = 0 για να φιλτραριστεί από τον Server
            dummy_payload = np.zeros(len(selected_indices), dtype=np.float64)
            return [dummy_payload], 0, {}

    def evaluate(self, parameters, config):
        self.model.set_weights(parameters)
        
        with qml.Tracker() as tracker:
            loss, accuracy = self.model.evaluate(self.x_test, self.y_test, verbose=0)
            y_pred_probs = self.model.predict(self.x_test, verbose=0)
            
        executions = tracker.totals.get('executions', 0)
        y_pred = np.argmax(y_pred_probs, axis=1)
        
        try:
            auc_score = roc_auc_score(self.y_test, y_pred_probs, multi_class='ovr')
        except ValueError:
            auc_score = np.nan 

        f1 = float(f1_score(self.y_test, y_pred, average='macro', zero_division=0))
        precision = float(precision_score(self.y_test, y_pred, average='macro', zero_division=0))
        recall = float(recall_score(self.y_test, y_pred, average='macro', zero_division=0))
        
        metrics_dict = {
            "accuracy": float(accuracy),
            "f1_score": f1,
            "precision": precision,
            "recall": recall,
            "auc": float(auc_score),
            "executions": float(executions)
        }

        return float(loss), len(self.x_test), metrics_dict

# ==========================================
# 5. CLIENT FACTORY
# ==========================================
CLIENT_DATA_CACHE = {}

def client_fn(context: Context) -> fl.client.Client:
    cid = context.node_config["partition-id"]
    client_id = int(cid)
    
    if client_id not in CLIENT_DATA_CACHE:
        partition = fds.load_partition(client_id, "train")
        partition.set_format("numpy")
        
        X_client = np.array(partition["image"]).reshape(-1, N_FEATURES).astype('float64') / 255.0
        y_client = np.array(partition["character"])
        
        split_idx = int(len(X_client) * 0.8)
        X_train, y_train = X_client[:split_idx], y_client[:split_idx]
        X_test, y_test = X_client[split_idx:], y_client[split_idx:]
        
        # Debugging Limits
        DEBUG_LIMIT = 32  
        X_train, y_train = X_train[:DEBUG_LIMIT], y_train[:DEBUG_LIMIT]
        X_test, y_test = X_test[:DEBUG_LIMIT], y_test[:DEBUG_LIMIT]

        CLIENT_DATA_CACHE[client_id] = (X_train, y_train, X_test, y_test)
    else:
        X_train, y_train, X_test, y_test = CLIENT_DATA_CACHE[client_id]
    
    return FlowerClient(cid, X_train, y_train, X_test, y_test).to_client()

# ==========================================
# 6. SERVER STRATEGY
# ==========================================
class SeedSynchronizedStrategy(fl.server.strategy.FedAvg):
    def __init__(self, total_params, model_shapes, activation_rate=0.2, **kwargs):
        super().__init__(**kwargs)
        self.total_params = total_params
        self.model_shapes = model_shapes
        self.activation_rate = activation_rate
        
        flat_initial = np.concatenate([w.flatten() for w in dummy_weights])
        self.global_weights = flat_initial

    def initialize_parameters(self, client_manager):
        unflattened_weights = []
        current_index = 0
        for shape in self.model_shapes:
            size = int(np.prod(shape))
            layer_weights = self.global_weights[current_index : current_index + size].reshape(shape)
            unflattened_weights.append(layer_weights)
            current_index += size
            
        return fl.common.ndarrays_to_parameters(unflattened_weights)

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

        # Αποφυγή ZeroDivisionError αν όλα τα clients κρασάρουν
        total_examples = sum([fit_res.num_examples for _, fit_res in results])
        if total_examples == 0:
            print(f"\n[Server] Προειδοποίηση: Όλοι οι επιλεγμένοι clients απέτυχαν στον γύρο {server_round}. Ακύρωση aggregation.")
            unflattened_weights = []
            current_index = 0
            for shape in self.model_shapes:
                size = int(np.prod(shape))
                layer_weights = self.global_weights[current_index : current_index + size].reshape(shape)
                unflattened_weights.append(layer_weights)
                current_index += size
            return fl.common.ndarrays_to_parameters(unflattened_weights), {}

        mask, selected_indices = generate_sparse_mask(
            seed=server_round, 
            total_params=self.total_params, 
            activation_rate=self.activation_rate
        )
        
        aggregated_sparse_payload = np.zeros(len(selected_indices), dtype=np.float64)
        for _, fit_res in results:
            if fit_res.num_examples == 0:
                continue
                
            compressed_payload = fl.common.parameters_to_ndarrays(fit_res.parameters)[0]
            weight = fit_res.num_examples / total_examples
            aggregated_sparse_payload += compressed_payload * weight

        self.global_weights[selected_indices] = aggregated_sparse_payload
        
        unflattened_weights = []
        current_index = 0
        for shape in self.model_shapes:
            size = int(np.prod(shape))
            layer_weights = self.global_weights[current_index : current_index + size].reshape(shape)
            unflattened_weights.append(layer_weights)
            current_index += size
        
        return fl.common.ndarrays_to_parameters(unflattened_weights), {}

# ==========================================
# 7. START SIMULATION
# ==========================================
if __name__ == "__main__":
    max_cores = multiprocessing.cpu_count()
    
    strategy = SeedSynchronizedStrategy(
        total_params=TOTAL_PARAMS,
        model_shapes=MODEL_SHAPES,
        activation_rate=0.2,
        fraction_fit=0.5,
        fraction_evaluate=0.5,
        min_fit_clients=2,
        min_evaluate_clients=2,
        min_available_clients=NUM_CLIENTS,
        evaluate_metrics_aggregation_fn=aggregate_metrics 
    )
    
    print(f"[*] Starting Flower Simulation with {NUM_CLIENTS} clients using {max_cores} CPU Cores...")
    
    fl.simulation.start_simulation(
        client_fn=client_fn,
        num_clients=NUM_CLIENTS,
        config=fl.server.ServerConfig(num_rounds=5),
        strategy=strategy,
        client_resources={"num_cpus": 1.0, "num_gpus": 0.0},
        ray_init_args={"num_cpus": max_cores}
    )