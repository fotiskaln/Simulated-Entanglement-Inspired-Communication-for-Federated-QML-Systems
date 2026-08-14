import pennylane as qml
import numpy as np
import tensorflow as tf

tf.keras.backend.set_floatx('float64')

# Define global quantum configuration
n_qubits = 3

def create_qnode():
    # Καρφώνουμε το C++ CPU simulator για απόλυτη παραλληλία, αγνοώντας την GPU.
    # Προσθήκη c_dtype=np.complex128 για απόλυτη συμβατότητα με το tf.float64 (double) του TensorFlow.
    dev = qml.device("lightning.qubit", wires=n_qubits + 1, c_dtype=np.complex128)
    print("[*] PennyLane Quantum Device: lightning.qubit (CPU Parallel Mode - 64-bit locked)")
   
    @qml.qnode(dev, interface="tf", diff_method="parameter-shift")
    def _qnode(inputs, weights_list):
        # Αυστηρό casting σε 64-bit precision μέσα στο graph για αποφυγή InvalidArgumentError
        inputs = tf.cast(inputs, tf.float64)
        weights_list = tf.cast(weights_list, tf.float64)
        
        qml.AngleEmbedding(inputs, wires=range(n_qubits + 1))

        # Το weights_list είναι πλέον ένα 1D tf.Tensor (αφαιρέσαμε το unstack). 
        # Το indexing μέσα στην custom_layer (π.χ. weights[index]) λειτουργεί εγγενώς στο TensorFlow.
        custom_layer(weights_list, n_qubits)
       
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
# Self Build Keras
# ==========================================

def build_feature_extractor(n_inputs):
    model = tf.keras.Sequential([
        tf.keras.layers.Dense(4, activation=tf.nn.relu, input_shape=(n_inputs,))
    ])
    return model

def build_classifier(n_classes):
    model = tf.keras.Sequential([
        tf.keras.layers.Dense(n_classes, activation=tf.nn.softmax)
    ])
    return model