import pennylane as qml
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

# Define global quantum configuration
n_qubits = 3
dev = qml.device("default.qubit", wires=n_qubits + 1)

def custom_layer(weights, n_qubits):
    # Start index for weights tracking
    index = 0  

    # First block of RY rotations
    for i in range(n_qubits + 1):
        qml.RY(weights[index], wires=i)
        index += 1

    # First CNOT entangling ring
    pairs = [(0, 1), (1, 2), (2, 3), (3, 0)]
    for pair in pairs:
        qml.CNOT(wires=pair)

    # Second block of RY rotations
    for i in range(n_qubits + 1):
        qml.RY(weights[index], wires=i)
        index += 1

    # Second CNOT layer
    pairs = [(0, 2), (2, 0)]
    for pair in pairs:
        qml.CNOT(wires=pair)

    # Single qubit repeated RY rotations
    qml.RY(weights[index], wires=3)
    index += 1
    qml.RY(weights[index], wires=3)
    index += 1

    # Nested RY loop
    for j in range(2):
        for i in range(n_qubits):
            qml.RY(weights[index], wires=i)
            index += 1

    # Third CNOT entangling ring
    pairs = [(0, 1), (1, 2), (2, 3), (3, 0)]
    for pair in pairs:
        qml.CNOT(wires=pair)

    # First block of RZ rotations
    for i in range(n_qubits + 1):
        qml.RZ(weights[index], wires=i)
        index += 1

    # Fourth CNOT layer
    pairs = [(0, 2), (2, 0)]
    for pair in pairs:
        qml.CNOT(wires=pair)

    # Repeated RY rotations
    qml.RY(weights[index], wires=3)
    index += 1
    qml.RY(weights[index], wires=3)
    index += 1

    # Final RZ rotations
    for i in range(n_qubits):
        qml.RZ(weights[index], wires=i)
        index += 1

    # Final RY rotations
    for i in range(n_qubits):
        qml.RY(weights[index], wires=i)
        index += 1

    # Fifth CNOT entangling ring
    pairs = [(0, 1), (1, 2), (2, 3), (3, 0)]
    for pair in pairs:
        qml.CNOT(wires=pair)

    # Last RZ block
    for i in range(n_qubits + 1):
        qml.RZ(weights[index], wires=i)
        index += 1

    return index


@qml.qnode(dev)
def qnode(inputs, weights):
    # Embed classical data into quantum state
    qml.AngleEmbedding(inputs, wires=range(n_qubits + 1))
    
    # Apply parameterized layers
    for w in weights:
        custom_layer(w, n_qubits)
        
    # Measure expectation values in Pauli-Z basis
    outputs = [qml.expval(qml.PauliZ(wires=i)) for i in range(n_qubits)]
    
    return outputs

def build_hybrid_model(n_inputs, n_classes=2, learning_rate=0.01):
    # Define quantum layer parameters
    n_layers = 1
    total_weights = 32
    weight_shapes = {"weights": (n_layers, total_weights + 1)}

    # Convert QNode to Keras Layer
    qlayer = qml.qnn.KerasLayer(qnode, weight_shapes, output_dim=n_qubits)

    # Build sequential hybrid architecture
    model = Sequential([
        Dense(4, activation=tf.nn.relu, input_shape=(n_inputs,)),
        qlayer,
        Dense(n_classes, activation=tf.nn.softmax)
    ])

    # Compile model
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    return model