'''import flwr as fl
import numpy as np
# Import όπως ακριβώς αναφέρεται στον οδηγό
from src.quantum_models.qnn_pennylane import build_hybrid_model

# TODO: Εδώ θα προστεθεί αργότερα η συνάρτηση load_data() για το FEMNIST
def load_dummy_data():
    """Δημιουργία dummy δεδομένων αυστηρά για το initial stability run."""
    X_train = np.random.rand(100, 113) # 113 features όπως στο αρχικό dataset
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
        # Επιστρέφει τα βάρη του μοντέλου ως λίστα από NumPy arrays
        return self.model.get_weights()

    def fit(self, parameters, config):
        # Ενημερώνει το τοπικό μοντέλο με τα βάρη του Server
        self.model.set_weights(parameters)
        
        # Τοπική εκπαίδευση (1 epoch για γρήγορο τεστ)
        self.model.fit(self.x_train, self.y_train, epochs=1, batch_size=32, verbose=0)
        
        # Επιστρέφει τα νέα βάρη, τον αριθμό των δειγμάτων, και επιπλέον metrics (κενό προς το παρόν)
        return self.model.get_weights(), len(self.x_train), {}

    def evaluate(self, parameters, config):
        # Ενημερώνει το τοπικό μοντέλο με τα βάρη του Server
        self.model.set_weights(parameters)
        
        # Αξιολόγηση
        loss, accuracy = self.model.evaluate(self.x_test, self.y_test, verbose=0)
        
        # Επιστρέφει loss, πλήθος δειγμάτων, και ένα λεξικό με τα metrics που ζήτησε η μέντορας
        return float(loss), len(self.x_test), {"accuracy": float(accuracy)}

def main():
    # Φόρτωση τοπικών δεδομένων
    (X_train, y_train), (X_test, y_test) = load_dummy_data()
    
    # Αρχικοποίηση του Υβριδικού Μοντέλου
    model = build_hybrid_model(X_train.shape[1])
    
    # Μεταγλώττιση (Compile)
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    
    # Εκκίνηση του Client και σύνδεση στον τοπικό Server
    client = FlowerClient(model, X_train, y_train, X_test, y_test)
    fl.client.start_client(server_address="127.0.0.1:8080", client=client.to_client())

if __name__ == "__main__":
    main()'''