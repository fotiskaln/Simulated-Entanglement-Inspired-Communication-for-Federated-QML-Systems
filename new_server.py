import flwr as fl
import numpy as np
from flwr.server.strategy import FedAvg
from src.federated.new_shared_seed import generate_sparse_mask

# Κάνουμε import το μοντέλο μας για να διαβάσουμε τα σχήματα των βαρών
from src.quantum_models.qnn_pennylane import build_hybrid_model

# 1. Φτιάχνουμε ένα "εικονικό" μοντέλο στον server για να βρούμε τα ακριβή σχήματα (shapes)
# 113 είναι τα features του dummy dataset (που όρισες στο X_train.shape[1])
dummy_model = build_hybrid_model(113)
dummy_weights = dummy_model.get_weights()

# Υπολογίζουμε τον συνολικό αριθμό παραμέτρων και κρατάμε τα σχήματα των Keras Layers
MODEL_SHAPES = [w.shape for w in dummy_weights]
TOTAL_PARAMS = sum(np.prod(s) for s in MODEL_SHAPES)
print(f"[*] Ο Server εντόπισε {TOTAL_PARAMS} συνολικές παραμέτρους στο μοντέλο.")

class SeedSynchronizedStrategy(FedAvg):
    def __init__(self, total_params, model_shapes, activation_rate=0.2, **kwargs):
        super().__init__(**kwargs)
        self.total_params = total_params
        self.model_shapes = model_shapes
        self.activation_rate = activation_rate
        
        # Το αρχικό παγκόσμιο μοντέλο (flattened σε μια μεγάλη ευθεία γραμμή)
        flat_initial = np.concatenate([w.flatten() for w in dummy_weights])
        self.global_weights = flat_initial

    def configure_fit(self, server_round, parameters, client_manager):
        # Πρέπει να στείλουμε το server_round στους clients μέσω του config!
        config = {"server_round": server_round}
        fit_ins = fl.common.FitIns(parameters, config)
        
        # Ζητάμε από τους clients να εκπαιδευτούν (απαιτούμε 2 clients)
        clients = client_manager.sample(num_clients=2, min_num_clients=2)
        return [(client, fit_ins) for client in clients]

    def aggregate_fit(self, server_round, results, failures):
        if not results:
            return None, {}

        # 1. Βρίσκουμε τη μάσκα του τρέχοντος γύρου
        mask, selected_indices = generate_sparse_mask(
            seed=server_round, 
            total_params=self.total_params, 
            activation_rate=self.activation_rate
        )

        reconstructed_weights_list = []
        total_examples = 0

        # 2. Αποσυμπίεση των δεδομένων των Clients
        for client_proxy, fit_res in results:
            compressed_payload = fl.common.parameters_to_ndarrays(fit_res.parameters)[0]
            num_examples = fit_res.num_examples
            
            reconstructed = np.copy(self.global_weights)
            # ΤΩΡΑ ΤΑ ΜΕΓΕΘΗ (Π.Χ. 99) ΘΑ ΤΑΙΡΙΑΖΟΥΝ ΑΠΟΛΥΤΑ!
            reconstructed[selected_indices] = compressed_payload
            
            reconstructed_weights_list.append((reconstructed, num_examples))
            total_examples += num_examples

        # 3. Τώρα κάνουμε τον κλασικό υπολογισμό FedAvg (Μέσος Όρος)
        weighted_sum = np.zeros(self.total_params)
        for weights, num_examples in reconstructed_weights_list:
            weighted_sum += weights * (num_examples / total_examples)

        # Ανανεώνουμε το Global Model
        self.global_weights = weighted_sum
        
        # 4. UNFLATTEN: Επαναφορά στα αρχικά σχήματα του Keras!
        # Το Keras θα "κράσαρε" αν του στέλναμε 1D array. Το κόβουμε ξανά σε κομμάτια.
        unflattened_weights = []
        current_index = 0
        for shape in self.model_shapes:
            size = int(np.prod(shape))
            layer_weights = self.global_weights[current_index : current_index + size].reshape(shape)
            unflattened_weights.append(layer_weights)
            current_index += size
        
        parameters_aggregated = fl.common.ndarrays_to_parameters(unflattened_weights)
        
        return parameters_aggregated, {}

# Για να ξεκινήσει ο Server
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