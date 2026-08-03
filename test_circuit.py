import pennylane as qml
import matplotlib.pyplot as plt
import numpy as np

# Κάνουμε import το κύκλωμα που φτιάξαμε στο προηγούμενο βήμα
from src.quantum_models.qnn_pennylane import qnode, n_qubits

def draw_my_circuit():
    print("Προετοιμασία σχεδίασης κβαντικού κυκλώματος...")
    
    # 1. Δημιουργία τυχαίων dummy δεδομένων (Inputs)
    # Το κύκλωμα έχει n_qubits=3, άρα 4 καλώδια (wires 0, 1, 2, 3)
    # Το AngleEmbedding χρειάζεται 1 τιμή για κάθε καλώδιο.
    dummy_inputs = np.random.rand(n_qubits + 1)
    
    # 2. Δημιουργία τυχαίων βαρών (Weights)
    # Ξέρουμε από τον κώδικα ότι η custom_layer καταναλώνει 32 βάρη
    total_weights = 32
    n_layers = 1
    dummy_weights = np.random.rand(n_layers, total_weights)
    
    # 3. Σχεδίαση με τη χρήση του Matplotlib
    # Καλούμε το qnode περνώντας του τα dummy data
    fig, ax = qml.draw_mpl(qnode)(dummy_inputs, dummy_weights)
    
    # Προσθήκη τίτλου και εμφάνιση
    plt.title("Parameterized Quantum Circuit (Ansatz)")
    plt.show()

if __name__ == "__main__":
    draw_my_circuit()