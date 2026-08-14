'''

Not used in the current version of the code, but kept for reference. 



import numpy as np

def sparse_parameter_shift(qnode, data_input, weights, mask):
    gradients = np.zeros_like(weights)
    shift = np.pi / 2.0
    
    
    for i in range(len(weights)):
        
        if mask[i] == 0:
            continue
            
        
        weights_plus = np.copy(weights)
        weights_plus[i] += shift
        res_plus = qnode(data_input, weights_plus)
        
        
        weights_minus = np.copy(weights)
        weights_minus[i] -= shift
        res_minus = qnode(data_input, weights_minus)
        
        
        gradients[i] = (res_plus - res_minus) / 2.0
        
    return gradients


'''