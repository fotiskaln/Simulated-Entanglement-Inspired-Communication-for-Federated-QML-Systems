# Suppress TensorFlow warnings
import os
import logging
import warnings
import tensorflow as tf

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
import numpy as np
import pennylane as qml
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from flwr_datasets import FederatedDataset

from src.quantum_models.qnn_pennylane import build_hybrid_model
from src.federated.new_shared_seed import generate_sparse_mask

# ==========================================
# 1. SETUP & CONSTANTS
# ==========================================
NUM_CLIENTS = 10  # Μπορείς να βάλεις 50 ή 100 αργότερα
N_FEATURES = 784  # MNIST images are 28x28 = 784 pixels

# Initialize Federated Dataset (Downloads and partitions MNIST automatically)
fds = FederatedDataset(dataset="mnist", partitioners={"train": NUM_CLIENTS})

# Dummy model for the Server to learn shapes
dummy_model = build_hybrid_model(N_FEATURES)
dummy_weights = dummy_model.get_weights()
MODEL_SHAPES = [w.shape for w in dummy_weights]
TOTAL_PARAMS = sum(np.prod(s) for s in MODEL_SHAPES)
print(f"[*] Server detected {TOTAL_PARAMS} total parameters in the model.")

# ==========================================
# 2. FLOWER CLIENT
# ==========================================
class FlowerClient(fl.client.NumPyClient):
    def __init__(self, cid, model, x_train, y_train, x_test, y_test):
        self.cid = cid
        self.model = model
        self.x_train = x_train
        self.y_train = y_train
        self.x_test = x_test
        self.y_test = y_test

    def get_parameters(self, config):
        return self.model.get_weights()

    def fit(self, parameters, config):
        self.model.set_weights(parameters)
        server_round = config.get("server_round", 1)
        
        current_weights = self.model.get_weights()
        flat_weights = np.concatenate([w.flatten() for w in current_weights])
        
        activation_rate = 0.2 
        mask, selected_indices = generate_sparse_mask(
            seed=server_round, 
            total_params=TOTAL_PARAMS, 
            activation_rate=activation_rate
        )
        
        # Track quantum executions
        with qml.Tracker() as tracker:
            # Simulated training (noise addition)
            learning_updates = np.random.normal(0, 0.01, size=len(selected_indices))
            flat_weights[selected_indices] += learning_updates
            
        executions = tracker.totals.get('executions', 0)
        compressed_payload = flat_weights[selected_indices]
        
        payload_bytes = len(compressed_payload) * 8
        payload_kb = payload_bytes / 1024
        print(f"[Client {self.cid} - Fit] Uplink Cost: {len(compressed_payload)} params | {payload_bytes} Bytes ({payload_kb:.2f} KB)")
        
        return [compressed_payload], len(self.x_train), {"executions": executions}

    def evaluate(self, parameters, config):
        self.model.set_weights(parameters)
        
        with qml.Tracker() as tracker:
            loss, accuracy = self.model.evaluate(self.x_test, self.y_test, verbose=0)
            y_pred_probs = self.model.predict(self.x_test, verbose=0)
            
        executions = tracker.totals.get('executions', 0)
        
        if y_pred_probs.shape[1] > 1: 
            y_pred = np.argmax(y_pred_probs, axis=1)
            auc_score = 0.0 
        else: 
            y_pred = (y_pred_probs > 0.5).astype(int)
            auc_score = roc_auc_score(self.y_test, y_pred_probs)

        f1 = f1_score(self.y_test, y_pred, average='macro', zero_division=0)
        precision = precision_score(self.y_test, y_pred, average='macro', zero_division=0)
        recall = recall_score(self.y_test, y_pred, average='macro', zero_division=0)
        
        metrics_dict = {
            "accuracy": float(accuracy),
            "f1_score": float(f1),
            "precision": float(precision),
            "recall": float(recall),
            "auc": float(auc_score),
            "executions": int(executions)
        }
        
        return float(loss), len(self.x_test), metrics_dict

# ==========================================
# 3. CLIENT FACTORY (Loads data per client)
# ==========================================
def client_fn(cid: str) -> fl.client.Client:
    """Creates a FlowerClient instance for the given client ID."""
    # Load specific client's partition
    partition = fds.load_partition(int(cid), "train")
    partition.set_format("numpy")
    
    # Flatten 28x28 images to 784 and normalize to [0, 1]
    X = partition["image"].reshape(-1, N_FEATURES) / 255.0
    y = partition["label"]
    
    # Split into 80% train, 20% test for local evaluation
    split_idx = int(len(X) * 0.8)
    X_train, y_train = X[:split_idx], y[:split_idx]
    X_test, y_test = X[split_idx:], y[split_idx:]
    
    model = build_hybrid_model(N_FEATURES, n_classes=10) # MNIST has 10 classes (0-9)
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    
    return FlowerClient(cid, model, X_train, y_train, X_test, y_test).to_client()

# ==========================================
# 4. SERVER STRATEGY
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
        
        # Sample clients based on fraction_fit (e.g., 50% of clients per round)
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
# 5. START SIMULATION
# ==========================================
if __name__ == "__main__":
    strategy = SeedSynchronizedStrategy(
        total_params=TOTAL_PARAMS,
        model_shapes=MODEL_SHAPES,
        activation_rate=0.2,
        fraction_fit=0.5,       # Train 50% of clients each round (5 clients)
        fraction_evaluate=0.5,  # Evaluate on 50% of clients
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
        # Restrict resources to avoid crashing your machine (1 CPU core per virtual client)
        client_resources={"num_cpus": 1.0, "num_gpus": 0.0} 
    )