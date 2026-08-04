import flwr as fl
import numpy as np
from flwr.server.strategy import FedAvg
from src.federated.new_shared_seed import generate_sparse_mask

TOTAL_PARAMS = 100 # Πρέπει να είναι το ίδιο με του client

class SeedSynchronizedStrategy(FedAvg):
    def __init__(self, total_params, activation_rate=0.2, **kwargs):
        super().__init__(**kwargs)
        self.total_params = total_params
        self.activation_rate = activation_rate
        # Ο Server κρατάει το Παγκόσμιο Μοντέλο
        self.global_weights = np.random.uniform(low=-np.pi, high=np.pi, size=(total_params,))

    def configure_fit(self, server_round, parameters, client_manager):
        # Πρέπει να στείλουμε το server_round στους clients μέσω του config!
        config = {"server_round": server_round}
        fit_ins = fl.common.FitIns(parameters, config)
        
        # Ζητάμε από τους clients να εκπαιδευτούν
        clients = client_manager.sample(fraction=1.0, min_num_clients=2)
        return [(client, fit_ins) for client in clients]

    def aggregate_fit(self, server_round, results, failures):
        if not results:
            return None, {}

        # 1. Βρίσκουμε τη μάσκα του τρέχοντος γύρου (αφού ξέρουμε το round/seed)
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
            
            # Φτιάχνουμε ένα αντίγραφο του Global Model για να το ενημερώσουμε
            reconstructed = np.copy(self.global_weights)
            
            # Βάζουμε τα ΚΑΙΝΟΥΡΓΙΑ στοιχεία στις ΣΩΣΤΕΣ θέσεις!
            reconstructed[selected_indices] = compressed_payload
            
            reconstructed_weights_list.append((reconstructed, num_examples))
            total_examples += num_examples

        # 3. Τώρα κάνουμε τον κλασικό υπολογισμό FedAvg
        # Προσθέτουμε τα βάρη ανάλογα με τα δεδομένα του κάθε client
        weighted_sum = np.zeros(self.total_params)
        for weights, num_examples in reconstructed_weights_list:
            weighted_sum += weights * (num_examples / total_examples)

        # 4. Ανανεώνουμε το Global Model του Server
        self.global_weights = weighted_sum
        
        # Μετατρέπουμε ξανά σε μορφή Parameters για το Flower
        parameters_aggregated = fl.common.ndarrays_to_parameters([self.global_weights])
        
        return parameters_aggregated, {}

# Για να ξεκινήσει ο Server
def start_server():
    strategy = SeedSynchronizedStrategy(
        total_params=TOTAL_PARAMS,
        activation_rate=0.2
    )
    
    fl.server.start_server(
        server_address="0.0.0.0:8080",
        config=fl.server.ServerConfig(num_rounds=5),
        strategy=strategy
    )

if __name__ == "__main__":
    start_server()