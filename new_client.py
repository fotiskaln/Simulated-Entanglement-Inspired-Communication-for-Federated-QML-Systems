import flwr as fl
import numpy as np
import tensorflow as tf
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

# Τα imports από τα δικά μας αρχεία
from src.quantum_models.qnn_pennylane import build_hybrid_model
from src.federated.new_shared_seed import generate_sparse_mask

# TODO: Ο μέντορας ζήτησε να αφαιρεθούν τα Dummy δεδομένα. 
# Επόμενο βήμα μας είναι να φτιάξουμε τη load_femnist_data() στο data_processing.py!
def load_dummy_data():
    """ΠΡΟΣΩΡΙΝΑ dummy δεδομένα για το initial stability run."""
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
        # 1. Ενημέρωση τοπικού μοντέλου με τα Global βάρη
        self.model.set_weights(parameters)
        
        # 2. Λήψη του τρέχοντος γύρου από τον Server (Αυτό είναι το Shared Seed μας!)
        server_round = config.get("server_round", 1)
        
        # 3. Εξαγωγή και Flatten των βαρών (Το Keras τα έχει σε λίστα από arrays)
        current_weights = self.model.get_weights()
        # Δημιουργούμε ένα μεγάλο 1D array για να εφαρμόσουμε τη μάσκα εύκολα
        flat_weights = np.concatenate([w.flatten() for w in current_weights])
        total_params = len(flat_weights)
        
        # 4. Δημιουργία της Μάσκας (Ποιες παραμέτρους θα κάνουμε update)
        activation_rate = 0.2 # Ανανεώνουμε μόνο το 20% των βαρών
        mask, selected_indices = generate_sparse_mask(
            seed=server_round, 
            total_params=total_params, 
            activation_rate=activation_rate
        )
        
        # 5. ΤΟΠΙΚΗ ΕΚΠΑΙΔΕΥΣΗ (Αντικαθιστά το self.model.fit)
        # Εδώ κανονικά θα καλούμε την sparse_parameter_shift για το κβαντικό επίπεδο.
        # Προς το παρόν, κάνουμε simulate την τοπική εκπαίδευση ΜΟΝΟ για τα ενεργά βάρη,
        # προσθέτοντας λίγο 'θόρυβο εκπαίδευσης' για να δούμε ότι το δίκτυο επικοινωνεί σωστά.
        
        # Προσομοιώνουμε ότι το μοντέλο έμαθε κάτι και άλλαξε ΜΟΝΟ τα επιλεγμένα βάρη
        learning_updates = np.random.normal(0, 0.01, size=len(selected_indices))
        flat_weights[selected_indices] += learning_updates
        
        # (Προαιρετικά: Επαναφέρουμε τα βάρη στο Keras model αν χρειάζεται για τοπικό evaluation)
        
        # 6. Η ΣΥΜΠΙΕΣΗ (Μείωση Communication Cost)
        # Εξάγουμε ΜΟΝΟ τις τιμές που άλλαξαν. 
        compressed_payload = flat_weights[selected_indices]
        
        # Επιστρέφουμε το μικρό (compressed) array στον Server αντί για όλο το μοντέλο!
        return [compressed_payload], len(self.x_train), {}

    def evaluate(self, parameters, config):
        # Ενημερώνει το τοπικό μοντέλο με τα βάρη του Server
        self.model.set_weights(parameters)
        
        # 1. Κλασικό Evaluation
        loss, accuracy = self.model.evaluate(self.x_test, self.y_test, verbose=0)
        
        # 2. Υπολογισμός Extra Metrics που ζήτησε ο μέντορας
        # Κάνουμε προβλέψεις (predictions) για να υπολογίσουμε F1, Precision, Recall
        y_pred_probs = self.model.predict(self.x_test, verbose=0)
        
        # Αν είναι binary classification (0 ή 1), μετατρέπουμε τις πιθανότητες σε κλάσεις
        if y_pred_probs.shape[1] > 1: # Multiclass (π.χ. softmax)
            y_pred = np.argmax(y_pred_probs, axis=1)
            auc_score = 0.0 # Θέλει ειδικό χειρισμό στο multiclass
        else: # Binary (π.χ. sigmoid)
            y_pred = (y_pred_probs > 0.5).astype(int)
            auc_score = roc_auc_score(self.y_test, y_pred_probs)

        # Υπολογισμός μετρικών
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
    
    # Ίδια αρχικοποίηση με πριν
    model = build_hybrid_model(X_train.shape[1])
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    
    client = FlowerClient(model, X_train, y_train, X_test, y_test)
    fl.client.start_client(server_address="127.0.0.1:8080", client=client.to_client())

if __name__ == "__main__":
    main()