'''


Not used in the current version of the code, but kept for reference.



import numpy as np

def generate_shared_latent_vector(size, seed=42):
    # Set PRNG seed
    np.random.seed(seed)
    
    # Generate Gaussian vector
    vector = np.random.randn(size)
    
    # Return normalized vector
    return vector / np.linalg.norm(vector)

def client_measurement(client_weights, seed=42):
    # Flatten weights to 1D array
    flattened_weights = np.concatenate([w.flatten() for w in client_weights])
    total_params = len(flattened_weights)
    
    # Generate shared entanglement vector
    shared_vector = generate_shared_latent_vector(total_params, seed)
    
    # Project weights onto shared vector (scalar measurement)
    measurement = np.dot(flattened_weights, shared_vector)
    
    # Return scalar and param count
    return measurement, total_params

def server_reconstruction_and_aggregation(client_measurements_list, original_weight_shapes, seed=42):
    num_clients = len(client_measurements_list)
    reconstructed_clients = []
    
    # 1. Reconstruct approximate weights for each client
    for measurement, total_params in client_measurements_list:
        
        # Regenerate the identical shared entanglement vector
        shared_vector = generate_shared_latent_vector(total_params, seed)
        
        # Scalar multiplication to reconstruct 1D weights
        approx_flattened_weights = measurement * shared_vector
        
        # Unflatten 1D array back to original Keras layer shapes
        approx_weights = []
        current_idx = 0
        for shape in original_weight_shapes:
            num_elements = np.prod(shape)
            layer_weights = approx_flattened_weights[current_idx : current_idx + num_elements]
            approx_weights.append(layer_weights.reshape(shape))
            current_idx += num_elements
            
        reconstructed_clients.append(approx_weights)
        
    # 2. Standard FedAvg on the reconstructed weights
    avg_weights = []
    num_layers = len(reconstructed_clients[0])
    
    for layer_idx in range(num_layers):
        layer_sum = reconstructed_clients[0][layer_idx].copy()
        for client_idx in range(1, num_clients):
            layer_sum += reconstructed_clients[client_idx][layer_idx]
            
        avg_weights.append(layer_sum / num_clients)
        
    return avg_weights'''