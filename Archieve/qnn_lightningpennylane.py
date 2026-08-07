'''


Not used in the current version of the code, but kept for reference. 






import pennylane as qml
import numpy as np
import tensorflow as tf

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.optimizers import Adam

# Ensure float64 precision matches the rest of your federated setup
tf.keras.backend.set_floatx('float64')

# Define global quantum configuration
n_qubits = 3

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

def build_hybrid_model(n_inputs, n_classes=62, learning_rate=0.01):
    # Instantiate device locally per call to ensure safe process-isolated C++ state execution
    dev = qml.device("lightning.qubit", wires=n_qubits + 1)

    @qml.qnode(dev, diff_method="adjoint")
    def qnode(inputs, weights):
        qml.AngleEmbedding(inputs, wires=range(n_qubits + 1))
        
        for w in weights:
            custom_layer(w, n_qubits)
            
        return [qml.expval(qml.PauliZ(wires=i)) for i in range(n_qubits)]

    n_layers = 1
    total_weights = 32
    weight_shapes = {"weights": (n_layers, total_weights)}

    qlayer = qml.qnn.KerasLayer(qnode, weight_shapes, output_dim=n_qubits)

    model = Sequential([
        Dense(4, activation=tf.nn.relu, input_shape=(n_inputs,)),
        qlayer,
        Dense(n_classes, activation=tf.nn.softmax)
    ])

    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    return model


'''