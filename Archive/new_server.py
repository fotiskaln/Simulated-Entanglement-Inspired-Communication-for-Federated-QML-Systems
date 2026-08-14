'''


Not used in the current version of the code, but kept for reference.




import flwr as fl
import numpy as np
from flwr.server.strategy import FedAvg
from src.federated.new_shared_seed import generate_sparse_mask

#imports
from src.quantum_models.qnn_pennylane import build_hybrid_model

#dummy model to determine the total number of parameters and their shapes
dummy_model = build_hybrid_model(113)
dummy_weights = dummy_model.get_weights()

#total number of parameters and their shapes
MODEL_SHAPES = [w.shape for w in dummy_weights]
TOTAL_PARAMS = sum(np.prod(s) for s in MODEL_SHAPES)
print(f"[*] Server found {TOTAL_PARAMS} total parameters in the model.")

class SeedSynchronizedStrategy(FedAvg):
    def __init__(self, total_params, model_shapes, activation_rate=0.2, **kwargs):
        super().__init__(**kwargs)
        self.total_params = total_params
        self.model_shapes = model_shapes
        self.activation_rate = activation_rate
        
        #Original weights of the model (flattened) to reconstruct the global model
        flat_initial = np.concatenate([w.flatten() for w in dummy_weights])
        self.global_weights = flat_initial

    def configure_fit(self, server_round, parameters, client_manager):
        #Send the current server round to clients so they can generate the same sparse mask
        config = {"server_round": server_round}
        fit_ins = fl.common.FitIns(parameters, config)
        
        # Need for more clients
        clients = client_manager.sample(num_clients=2, min_num_clients=2)
        return [(client, fit_ins) for client in clients]

    def aggregate_fit(self, server_round, results, failures):
        if not results:
            return None, {}

        #Original mask
        mask, selected_indices = generate_sparse_mask(
            seed=server_round, 
            total_params=self.total_params, 
            activation_rate=self.activation_rate
        )

        reconstructed_weights_list = []
        total_examples = 0

        #Decompress the received weights from clients and reconstruct the global model
        for client_proxy, fit_res in results:
            compressed_payload = fl.common.parameters_to_ndarrays(fit_res.parameters)[0]
            num_examples = fit_res.num_examples
            
            reconstructed = np.copy(self.global_weights)
            reconstructed[selected_indices] = compressed_payload
            
            reconstructed_weights_list.append((reconstructed, num_examples))
            total_examples += num_examples

        #Fedavg
        weighted_sum = np.zeros(self.total_params)
        for weights, num_examples in reconstructed_weights_list:
            weighted_sum += weights * (num_examples / total_examples)

        # Update the Global Model
        self.global_weights = weighted_sum
        
        #Reconstruct the original shapes of the Keras layers
        unflattened_weights = []
        current_index = 0
        for shape in self.model_shapes:
            size = int(np.prod(shape))
            layer_weights = self.global_weights[current_index : current_index + size].reshape(shape)
            unflattened_weights.append(layer_weights)
            current_index += size
        
        parameters_aggregated = fl.common.ndarrays_to_parameters(unflattened_weights)
        
        return parameters_aggregated, {}

#Server start
def start_server():
    strategy = SeedSynchronizedStrategy(
        total_params=TOTAL_PARAMS,
        model_shapes=MODEL_SHAPES,
        activation_rate=0.2,
        fraction_fit=1.0,
        fraction_evaluate=1.0,
        min_fit_clients=2,
        min_evaluate_clients=2,
        min_available_clients=2
    )
    
    fl.server.start_server(
        server_address="0.0.0.0:8081",
        config=fl.server.ServerConfig(num_rounds=5),
        strategy=strategy
    )

if __name__ == "__main__":
    start_server()

    
'''