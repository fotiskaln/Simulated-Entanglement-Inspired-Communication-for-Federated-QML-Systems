import flwr as fl
import numpy as np
import tensorflow as tf
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

#imports
from src.quantum_models.qnn_pennylane import build_hybrid_model
from src.federated.new_shared_seed import generate_sparse_mask

#initial run, then we will change to femnist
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
        #update the local model with the server's parameters
        self.model.set_weights(parameters)
        
        #determine the current server round to use as a seed for the sparse mask
        server_round = config.get("server_round", 1)
        
        #output and flatten the current weights of the model
        current_weights = self.model.get_weights()
        #1d array of all weights
        flat_weights = np.concatenate([w.flatten() for w in current_weights])
        total_params = len(flat_weights)
        
        #create a sparse mask to determine which weights will be updated
        activation_rate = 0.2 
        mask, selected_indices = generate_sparse_mask(
            seed=server_round, 
            total_params=total_params, 
            activation_rate=activation_rate
        )
        #Simulate local training by adding small random noise to the selected weights
        learning_updates = np.random.normal(0, 0.01, size=len(selected_indices))
        flat_weights[selected_indices] += learning_updates
        
        #Compress the updated weights by only sending the selected indices back to the server 
        compressed_payload = flat_weights[selected_indices]
        
        #Return to server the compressed payload and the number of training samples
        return [compressed_payload], len(self.x_train), {}

    def evaluate(self, parameters, config):
        #update the local model with the server's parameters
        self.model.set_weights(parameters)
        
        #Evaluate the model on the local test data
        loss, accuracy = self.model.evaluate(self.x_test, self.y_test, verbose=0)
        
        #Predict probabilities for AUC and other metrics
        y_pred_probs = self.model.predict(self.x_test, verbose=0)
        
        if y_pred_probs.shape[1] > 1: # Multiclass (π.χ. softmax)
            y_pred = np.argmax(y_pred_probs, axis=1)
            auc_score = 0.0 
        else:
            y_pred = (y_pred_probs > 0.5).astype(int)
            auc_score = roc_auc_score(self.y_test, y_pred_probs)

        #calc metrics
        f1 = f1_score(self.y_test, y_pred, average='macro', zero_division=0)
        precision = precision_score(self.y_test, y_pred, average='macro', zero_division=0)
        recall = recall_score(self.y_test, y_pred, average='macro', zero_division=0)
        
        metrics_dict = {
            "accuracy": float(accuracy),
            "f1_score": float(f1),
            "precision": float(precision),
            "recall": float(recall),
            "auc": float(auc_score)
        }
        
        return float(loss), len(self.x_test), metrics_dict

def main():
    (X_train, y_train), (X_test, y_test) = load_dummy_data()
    
    # Same initialization as before
    model = build_hybrid_model(X_train.shape[1])
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    
    client = FlowerClient(model, X_train, y_train, X_test, y_test)
    fl.client.start_client(server_address="127.0.0.1:8081", client=client.to_client())

if __name__ == "__main__":
    main()