import numpy as np

def generate_sparse_mask(seed, total_params, activation_rate=0.2):
    np.random.seed(seed)
    
    #calculate the number of active parameters based on the activation rate
    num_active = max(1, int(total_params * activation_rate))
    
    #select random (but synchronized) unique indices
    selected_indices = np.random.choice(total_params, size=num_active, replace=False)
    
    #create the mask with zeros and set 1s for the selected indices
    mask = np.zeros(total_params, dtype=int)
    mask[selected_indices] = 1
    
    return mask, selected_indices