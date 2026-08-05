'''


Not used in the current version of the code, but kept for reference. 



import numpy as np


# Standard Federated Averaging (FedAvg) Baseline for IID data
def standard_fedavg(client_weights_list):
   
    avg_weights = []
    num_clients = len(client_weights_list)
    
    # Iterate over each layer of the model
    for layer_idx in range(len(client_weights_list[0])):
        # Initialize the sum with the first client's layer weights
        layer_sum = client_weights_list[0][layer_idx].copy()
        
        # Add the weights from the rest of the clients
        for client_idx in range(1, num_clients):
            layer_sum += client_weights_list[client_idx][layer_idx]
            
        # Divide by total number of clients to get the average
        avg_weights.append(layer_sum / num_clients)
        
    return avg_weights

# Apply decrypted global weights to local client models
def update_client_models(client_models, global_weights):
    #Update local client models with the newly aggregated global weights.
    for model in client_models:
        # Assuming the model layers match the structure of global_weights
        weight_idx = 0
        for layer in model.layers:
            if hasattr(layer, "get_weights") and len(layer.get_weights()) > 0:
                # Basic Keras layers have [weights, biases] or just [weights]
                num_params = len(layer.get_weights())
                layer.set_weights(global_weights[weight_idx : weight_idx + num_params])
                weight_idx += num_params

'''