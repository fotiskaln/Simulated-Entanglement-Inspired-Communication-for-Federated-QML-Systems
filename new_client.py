'''


Not used in the current version of the code, but kept for reference.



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

# Regular imports
import flwr as fl
import numpy as np
import pennylane as qml
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

from src.quantum_models.qnn_pennylane import build_hybrid_model
from src.federated.new_shared_seed import generate_sparse_mask

# TODO: Replace dummy data with load_femnist_data()
def load_dummy_data():
    X_train = np.random.rand(100, 113) 
    y_train = np.random.randint(0, 2, 100)
    X_test = np.random.rand(20, 113)
    y_test = np.random.randint(0, 2, 20)
    return (X_train, y_train), (X_test, y_test)

class FlowerClient(fl.client.NumPyClient):
    def __init__(self, model, x_train, y_train, x_test, y_test):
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
        total_params = len(flat_weights)
        
        activation_rate = 0.2 
        mask, selected_indices = generate_sparse_mask(
            seed=server_round, 
            total_params=total_params, 
            activation_rate=activation_rate
        )
        
        # Track quantum executions
        with qml.Tracker() as tracker:
            # Simulated training (noise addition)
            learning_updates = np.random.normal(0, 0.01, size=len(selected_indices))
            flat_weights[selected_indices] += learning_updates
            
        # Executions will be 0 here until sparse_parameter_shift is fully integrated
        executions = tracker.totals.get('executions', 0)
        
        compressed_payload = flat_weights[selected_indices]
        
        # Calculate sparse payload size
        payload_bytes = len(compressed_payload) * 8
        payload_kb = payload_bytes / 1024
        print(f"[*] Uplink Cost (Sparse): {len(compressed_payload)} parameters | {payload_bytes} Bytes ({payload_kb:.2f} KB)")
        print(f"[*] Quantum Executions (Fit): {executions}")
        
        return [compressed_payload], len(self.x_train), {"executions": executions}

    def evaluate(self, parameters, config):
        self.model.set_weights(parameters)
        
        # Track quantum executions during forward pass
        with qml.Tracker() as tracker:
            loss, accuracy = self.model.evaluate(self.x_test, self.y_test, verbose=0)
            y_pred_probs = self.model.predict(self.x_test, verbose=0)
            
        executions = tracker.totals.get('executions', 0)
        print(f"[*] Quantum Executions (Evaluate): {executions}")
        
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

def main():
    (X_train, y_train), (X_test, y_test) = load_dummy_data()
    
    model = build_hybrid_model(X_train.shape[1])
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    
    client = FlowerClient(model, X_train, y_train, X_test, y_test)
    fl.client.start_client(server_address="127.0.0.1:8081", client=client.to_client())

if __name__ == "__main__":
    main()

'''