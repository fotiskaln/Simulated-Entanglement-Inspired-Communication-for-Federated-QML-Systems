'''


Not used in the current version of the code, but kept for reference.








#STOP TENSORFLOW WARNINGS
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
logger.setLevel(logging.ERROR) # Enforce only errors, not warnings
logger.addFilter(ComplexWarningFilter())
tf.keras.backend.set_floatx('float64')

#REGULAR IMPORTS
import flwr as fl
import numpy as np
from src.quantum_models.qnn_pennylane import build_hybrid_model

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
        self.model.fit(self.x_train, self.y_train, epochs=1, batch_size=32, verbose=0)
        
        # Get the new weights after local training
        weights = self.model.get_weights()
        
        # Calculate total parameters
        total_params = sum(w.size for w in weights)
        
        # Payload size in bytes and kilobytes (float64 = 8 bytes)
        payload_bytes = total_params * 8
        payload_kb = payload_bytes / 1024
        
        print(f"[*] Uplink Communication Cost (Baseline): {total_params} parameters | {payload_bytes} Bytes ({payload_kb:.2f} KB)")
        
        return weights, len(self.x_train), {}

    def evaluate(self, parameters, config):
        self.model.set_weights(parameters)
        
        loss, accuracy = self.model.evaluate(self.x_test, self.y_test, verbose=0)
        
        return float(loss), len(self.x_test), {"accuracy": float(accuracy)}

def main():
    (X_train, y_train), (X_test, y_test) = load_dummy_data()
 
    model = build_hybrid_model(X_train.shape[1])
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    
    client = FlowerClient(model, X_train, y_train, X_test, y_test)
    fl.client.start_client(server_address="127.0.0.1:8080", client=client.to_client())

if __name__ == "__main__":
    main()


'''