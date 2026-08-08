import pennylane as qml
import numpy as np
import tensorflow as tf

# Ενεργοποίηση αυστηρού float64 για απόλυτη συμβατότητα του TF με το PennyLane
tf.keras.backend.set_floatx('float64')

# Define global quantum configuration
n_qubits = 3

def create_qnode():
    """
    Instantiates the device and QNode only when called.
    This is CRITICAL for Ray workers to avoid C++ memory access violations.
    """
    dev = qml.device("lightning.qubit", wires=n_qubits + 1)
    
    @qml.qnode(dev, interface="tf", diff_method="parameter-shift")
    def _qnode(inputs, weights):
        inputs = tf.cast(inputs, tf.float64)
        # 4 χαρακτηριστικά εισόδου (n_qubits + 1 = 4 wires)
        qml.AngleEmbedding(inputs, wires=range(n_qubits + 1))
        
        # Το κύκλωμα με τις 32 παραμέτρους
        custom_layer(weights, n_qubits)
        
        # Επιστρέφουμε μετρήσεις (PauliZ) μόνο για τα 3 πρώτα qubits (κλάσεις)
        return [qml.expval(qml.PauliZ(wires=i)) for i in range(n_qubits)]
        
    return _qnode

def custom_layer(weights, n_qubits):
    index = 0  

    for i in range(n_qubits + 1):
        qml.RY(weights[index], wires=i)
        index += 1

    pairs = [(0, 1), (1, 2), (2, 3), (3, 0)]
    for pair in pairs:
        qml.CNOT(wires=pair)

    for i in range(n_qubits + 1):
        qml.RY(weights[index], wires=i)
        index += 1

    pairs = [(0, 2), (2, 0)]
    for pair in pairs:
        qml.CNOT(wires=pair)

    qml.RY(weights[index], wires=3)
    index += 1
    qml.RY(weights[index], wires=3)
    index += 1

    for j in range(2):
        for i in range(n_qubits):
            qml.RY(weights[index], wires=i)
            index += 1

    pairs = [(0, 1), (1, 2), (2, 3), (3, 0)]
    for pair in pairs:
        qml.CNOT(wires=pair)

    for i in range(n_qubits + 1):
        qml.RZ(weights[index], wires=i)
        index += 1

    pairs = [(0, 2), (2, 0)]
    for pair in pairs:
        qml.CNOT(wires=pair)

    qml.RY(weights[index], wires=3)
    index += 1
    qml.RY(weights[index], wires=3)
    index += 1

    for i in range(n_qubits):
        qml.RZ(weights[index], wires=i)
        index += 1

    for i in range(n_qubits):
        qml.RY(weights[index], wires=i)
        index += 1

    pairs = [(0, 1), (1, 2), (2, 3), (3, 0)]
    for pair in pairs:
        qml.CNOT(wires=pair)

    for i in range(n_qubits + 1):
        qml.RZ(weights[index], wires=i)
        index += 1

    return index

# ==========================================
# ΚΛΑΣΙΚΑ ΥΠΟΣΥΣΤΗΜΑΤΑ (Αποσυνδεδεμένα)
# ==========================================

def build_feature_extractor(n_inputs):
    """Συμπιέζει τα 784 pixels σε 4 χαρακτηριστικά για το AngleEmbedding."""
    model = tf.keras.Sequential([
        tf.keras.layers.Dense(4, activation=tf.nn.relu, input_shape=(n_inputs,))
    ])
    return model

def build_classifier(n_classes):
    """Παίρνει τις 3 εξόδους του QNode και βγάζει προβλέψεις για 62 κλάσεις."""
    model = tf.keras.Sequential([
        tf.keras.layers.Dense(n_classes, activation=tf.nn.softmax)
    ])
    return model