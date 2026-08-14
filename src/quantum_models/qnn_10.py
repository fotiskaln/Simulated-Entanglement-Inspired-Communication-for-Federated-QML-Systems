import numpy as np
import pennylane as qml

# --------------------------------------------------------------------------
# Circuit geometry
# --------------------------------------------------------------------------
N_QUBITS = 3                 # measured wires; the circuit uses N_QUBITS + 1
N_WIRES = N_QUBITS + 1
QUANTUM_PARAMS = 32          # total gate parameters in the ansatz
QUANTUM_INPUT_DIM = 4        # AngleEmbedding operates on all N_WIRES
QUANTUM_OUTPUT_DIM = 3       # one PauliZ expectation per measured wire

DEAD_PARAMS = np.array([28, 29, 30, 31], dtype=np.int64)
LIVE_PARAMS = np.setdiff1d(np.arange(QUANTUM_PARAMS), DEAD_PARAMS)


# ==========================================================================
# Ansatz
# ==========================================================================
def custom_layer(w, n=N_QUBITS):
    """Applies the 32-parameter ansatz. `w` is indexable and may mix PennyLane
    tensors with plain Python floats -- that mixing is what makes the sparse
    QNode below work (see make_sparse_qnode)."""
    idx = 0
    for i in range(n + 1):
        qml.RY(w[idx], wires=i); idx += 1
    for p in [(0, 1), (1, 2), (2, 3), (3, 0)]:
        qml.CNOT(wires=p)
    for i in range(n + 1):
        qml.RY(w[idx], wires=i); idx += 1
    for p in [(0, 2), (2, 0)]:
        qml.CNOT(wires=p)
    qml.RY(w[idx], wires=3); idx += 1
    qml.RY(w[idx], wires=3); idx += 1
    for _ in range(2):
        for i in range(n):
            qml.RY(w[idx], wires=i); idx += 1
    for p in [(0, 1), (1, 2), (2, 3), (3, 0)]:
        qml.CNOT(wires=p)
    for i in range(n + 1):
        qml.RZ(w[idx], wires=i); idx += 1
    for p in [(0, 2), (2, 0)]:
        qml.CNOT(wires=p)
    qml.RY(w[idx], wires=3); idx += 1
    qml.RY(w[idx], wires=3); idx += 1
    for i in range(n):
        qml.RZ(w[idx], wires=i); idx += 1
    for i in range(n):
        qml.RY(w[idx], wires=i); idx += 1
    for p in [(0, 1), (1, 2), (2, 3), (3, 0)]:
        qml.CNOT(wires=p)
    for i in range(n + 1):
        qml.RZ(w[idx], wires=i); idx += 1   
    return idx


# ==========================================================================
# Device
# ==========================================================================
def make_device(name="lightning.qubit"):
    """Training device. lightning.qubit is the right choice when parameter-shift
    generates thousands of independent tapes per step."""
    return qml.device(name, wires=N_WIRES, c_dtype=np.complex128)


def make_eval_device():
    """Evaluation device: default.qubit, NOT lightning.qubit.
    lightning.qubit executes a broadcast tape by expanding it into one C++ call
    per sample, so at 4 wires the binding overhead dominates the 16-amplitude
    linear algebra. default.qubit supports parameter broadcasting natively and
    propagates a single (batch, 16) statevector in numpy.
    """
    return qml.device("default.qubit", wires=N_WIRES)


# ==========================================================================
# QNode factories
# ==========================================================================
def make_sparse_qnode(dev, frozen_values, active_indices,
                      diff_method="parameter-shift"):
    """QNode whose only differentiable weight argument is the ACTIVE subset.
    """
    pos = {int(i): j for j, i in enumerate(active_indices)}
    frozen = [float(v) for v in frozen_values]

    @qml.qnode(dev, interface="tf", diff_method=diff_method)
    def _q(inputs, active):
        w = [active[pos[i]] if i in pos else frozen[i]
             for i in range(QUANTUM_PARAMS)]
        qml.AngleEmbedding(inputs, wires=range(N_WIRES))
        custom_layer(w)
        return [qml.expval(qml.PauliZ(wires=i)) for i in range(N_QUBITS)]

    return _q


def make_eval_qnode(dev):
    """Forward-only QNode: no interface, no autodiff, minimum overhead.
    Takes and returns plain numpy, so evaluate() never enters the TF graph."""
    @qml.qnode(dev, interface=None, diff_method=None)
    def _q(inputs, weights):
        qml.AngleEmbedding(inputs, wires=range(N_WIRES))
        custom_layer(list(weights))
        return [qml.expval(qml.PauliZ(wires=i)) for i in range(N_QUBITS)]
    return _q


# ==========================================================================
# Introspection helper 
# ==========================================================================
def find_dead_parameters(tol=1e-12, seed=0):
    """Returns the indices whose gradient is identically zero. Run this after
    ANY change to custom_layer(); the DEAD_PARAMS constant above must be kept
    in sync or the sparsity ablation becomes confounded."""
    import pennylane.numpy as pnp
    dev = make_device()

    @qml.qnode(dev)
    def circ(inputs, weights):
        qml.AngleEmbedding(inputs, wires=range(N_WIRES))
        custom_layer(weights)
        return [qml.expval(qml.PauliZ(wires=i)) for i in range(N_QUBITS)]

    rng = np.random.default_rng(seed)
    x = pnp.array(rng.random(QUANTUM_INPUT_DIM), requires_grad=False)
    w = pnp.array(rng.random(QUANTUM_PARAMS), requires_grad=True)
    jac = qml.jacobian(lambda ww: qml.math.stack(circ(x, ww)))(w)
    g = np.max(np.abs(np.asarray(jac)), axis=0)
    return np.where(g < tol)[0], g


if __name__ == "__main__":
    dead, g = find_dead_parameters()
    print(f"ansatz parameters : {QUANTUM_PARAMS}")
    print(f"dead indices      : {dead.tolist()}  (declared: {DEAD_PARAMS.tolist()})")
    print(f"live parameters   : {len(LIVE_PARAMS)}")
    print(f"max |grad|        : {g.max():.3e}")
    assert set(dead.tolist()) == set(DEAD_PARAMS.tolist()), \
        "DEAD_PARAMS is out of sync with custom_layer()"
    print("OK: DEAD_PARAMS in sync with the ansatz")