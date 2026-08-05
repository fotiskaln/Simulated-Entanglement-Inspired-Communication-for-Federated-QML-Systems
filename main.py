'''

Not used in the current version of the code, but kept for reference.





import os
import logging
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.datasets import make_classification

r"""

Due to the new version of TensorFlow, the following warning is raised:
WARNING:tensorflow:From C:\Users\christos\AppData\Local\Programs\Python\Python310\lib\site-packages\tensorflow\python\ops\nn_ops.py:4226: complex128 to an incompatible dtype float64. This will be an error in a future version of TensorFlow.
in order to suppress this warning, we set the environment variable TF_CPP_MIN_LOG_LEVEL to '2' and filter out the specific warning message using a custom logging filter.

"""

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2' 

class ComplexWarningFilter(logging.Filter):
    def filter(self, record):
        if 'complex128 to an incompatible dtype float64' in record.getMessage():
            return False
        return True

tf.get_logger().addFilter(ComplexWarningFilter())

tf.keras.backend.set_floatx('float64')

# Import custom modules from src
from src.data_processing import split_data_for_clients
from src.quantum_models.qnn_pennylane import build_hybrid_model
from src.federated.aggregation import standard_fedavg, update_client_models

def main():
    print("=== Starting Federated Quantum Machine Learning (FedAvg) ===")

    # System parameters
    NUM_CLIENTS = 3
    ITERATIONS = 3
    EPOCHS_PER_CLIENT = 3
    N_FEATURES = 4  
    
    # 1. Data Generation & Splitting
    X, y = make_classification(
        n_samples=150, 
        n_features=N_FEATURES, 
        n_informative=2, 
        n_redundant=0, 
        random_state=42
    )
    
    # Convert to DataFrame
    X_df = pd.DataFrame(X, columns=[f'feature_{i}' for i in range(N_FEATURES)])
    client_splits = split_data_for_clients(X_df, y, NUM_CLIENTS)

    # 2. Model Initialization
    global_model = build_hybrid_model(n_inputs=N_FEATURES)
    client_models = [build_hybrid_model(n_inputs=N_FEATURES) for _ in range(NUM_CLIENTS)]

    # Sync initial weights across all models
    initial_weights = global_model.get_weights()
    for model in client_models:
        model.set_weights(initial_weights)

    # 3. Federated Learning Loop
    for iteration in range(ITERATIONS):
        print(f"\n--- FL Round: {iteration + 1}/{ITERATIONS} ---")
        
        client_weights = []
        
        # Local training for each client
        for client_id in range(NUM_CLIENTS):
            print(f"  Training Client {client_id + 1}...")
            X_train, X_test, y_train, y_test = client_splits[client_id]
            
            # Fit local model
            client_models[client_id].fit(X_train, y_train, epochs=EPOCHS_PER_CLIENT, batch_size=16, verbose=0)
            
            # Extract post-training weights
            client_weights.append(client_models[client_id].get_weights())
       
        # Server aggregation (FedAvg)
        print("  Server: Aggregating weights (FedAvg)...")
        aggregated_weights = standard_fedavg(client_weights)
        
        # Update global and local models
        print("  Updating models with global weights...")
        global_model.set_weights(aggregated_weights)
        update_client_models(client_models, aggregated_weights)
       
        # Global model evaluation
        X_all_test = pd.concat([split[1] for split in client_splits])
        y_all_test = pd.concat([split[3] for split in client_splits])
        loss, accuracy = global_model.evaluate(X_all_test, y_all_test, verbose=0)
        print(f"  => Global Model Accuracy: {accuracy * 100:.2f}%")

    print("\n=== Experiment Completed Successfully ===")

if __name__ == "__main__":
    main()


'''