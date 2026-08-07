import pennylane as qml
import numpy as np
import tensorflow as tf

# Δεν χρειαζόμαστε πλέον imports από tensorflow.keras.models / layers / optimizers

tf.keras.backend.set_floatx('float64')

# Define global quantum configuration
n_qubits = 3
dev = qml.device("default.qubit", wires=n_qubits + 1)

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

# ΣΗΜΑΝΤΙΚΟ: Προσθήκη interface="tf" για εγγενή συνεργασία με το GradientTape
@qml.qnode(dev, interface="tf", diff_method="parameter-shift")
def qnode(inputs, weights):
    qml.AngleEmbedding(inputs, wires=range(n_qubits + 1))
    
    # Προσοχή: το weights τώρα θα είναι ένας 1D Tensor με τις 32 παραμέτρους
    # Το reshapping/indexing αναλαμβάνεται εσωτερικά.
    custom_layer(weights, n_qubits)
        
    outputs = [qml.expval(qml.PauliZ(wires=i)) for i in range(n_qubits)]
    
    return outputs

# ==========================================
# ΚΛΑΣΙΚΑ ΥΠΟΣΥΣΤΗΜΑΤΑ (Αποσυνδεδεμένα)
# ==========================================

def build_feature_extractor(n_inputs):
    """
    Αναλαμβάνει να συμπιέσει το διάνυσμα εισόδου (π.χ. 784 pixels)
    στον απαραίτητο αριθμό χαρακτηριστικών (4) για το AngleEmbedding.
    """
    model = tf.keras.Sequential([
        tf.keras.layers.Dense(4, activation=tf.nn.relu, input_shape=(n_inputs,))
    ])
    return model

def build_classifier(n_classes):
    """
    Αναλαμβάνει να διαβάσει τις εξόδους (expectation values) από το QNode
    και να τις ταξινομήσει στις επιθυμητές κλάσεις (π.χ. 62 για FEMNIST).
    """
    model = tf.keras.Sequential([
        tf.keras.layers.Dense(n_classes, activation=tf.nn.softmax)
    ])
    return model