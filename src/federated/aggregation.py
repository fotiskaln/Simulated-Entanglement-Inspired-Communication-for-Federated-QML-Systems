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

# Generate adaptive factors for each client (recycled from Epa's code)
def generate_adaptive_factors(num_clients, lower=0.5, upper=1.5):
    factors = [np.random.uniform(lower, upper) for _ in range(num_clients)]
    return factors

# Trust-based weighting using reputation scores
def trust_based_weighting(factors, reputation_scores):
    client_addresses = list(reputation_scores.keys())
    
    # Multiply random factor by the reputation score
    adjusted_factors = [factors[i] * reputation_scores[client_addresses[i]] for i in range(len(factors))]
    total_factor = sum(adjusted_factors)
    
    # Normalize the adjusted factors so they sum to 1
    adjusted_factors = [f / total_factor for f in adjusted_factors]
    
    return adjusted_factors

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