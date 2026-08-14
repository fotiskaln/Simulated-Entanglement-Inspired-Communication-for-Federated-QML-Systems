# ==========================================================================
# src/quantum_models/qnn_9c.py
#
# Quantum model for the Simulated-Entanglement FQML system.
# Everything circuit-related lives here: ansatz, device, QNode factories, and
# the properties of the ansatz (parameter count, dead parameters).
#
# This module deliberately does NOT import TensorFlow. The TF interface is
# selected by the string "tf" passed to qml.qnode; PennyLane resolves it
# internally. Keeping TF out of here means the module can be imported and
# inspected without touching TF global state (dtype policy, threading), which
# is exactly the state that caused the FIX-1 bug in the driver script.
#
# Being a real importable module (rather than code in __main__) also means the
# module body DOES execute inside Ray workers, unlike the simulation script.
# ==========================================================================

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

# --------------------------------------------------------------------------
# [FIX-2] Structurally dead parameters.
#
# The ansatz terminates in `for i in range(N_WIRES): qml.RZ(w[idx], wires=i)`
# immediately before `qml.expval(qml.PauliZ(...))`. RZ(theta) = exp(-i theta Z/2)
# is diagonal in the Z measurement basis and therefore commutes with the
# observable:
#
#     [RZ(theta), sigma_z] = 0  =>  <psi| RZ^dag sigma_z RZ |psi> = <psi| sigma_z |psi>
#
# so dL/dtheta_i == 0 EXACTLY for i in {28, 29, 30, 31}. Wire 3 is additionally
# never measured. Verified numerically: |grad| < 1e-12 at exactly these four
# indices, O(1e-1) everywhere else.
#
# The ansatz therefore has 28 effective parameters, not 32. Freezing a dead
# parameter costs nothing, which would bias any sparsity-vs-accuracy ablation
# upward; LIVE_PARAMS is the pool the shared mask must draw from.
#
# The clean long-term fix is to delete the terminal RZ block below.
# --------------------------------------------------------------------------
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
        qml.RZ(w[idx], wires=i); idx += 1        # <-- dead block, see FIX-2
    return idx


# ==========================================================================
# Device
# ==========================================================================
def make_device(name="lightning.qubit"):
    """Training device. lightning.qubit is the right choice when parameter-shift
    generates thousands of independent tapes per step."""
    return qml.device(name, wires=N_WIRES, c_dtype=np.complex128)


def make_eval_device():
    """[FIX-27] Evaluation device: default.qubit, NOT lightning.qubit.

    lightning.qubit executes a broadcast tape by expanding it into one C++ call
    per sample, so at 4 wires the binding overhead dominates the 16-amplitude
    linear algebra. default.qubit supports parameter broadcasting natively and
    propagates a single (batch, 16) statevector in numpy.

    Measured, forward-only, 2000 samples, 4 wires:

        device                 chunk   seconds   ms/sample   speed-up
        lightning.qubit c128     256      1.18       0.590       1.0x
        lightning.qubit c128    2000      1.03       0.516       1.1x
        default.qubit            256      0.09       0.043      13.7x
        default.qubit           2000      0.03       0.015      40.1x

    Agreement with lightning.qubit: max|difference| = 5.0e-16.

    Pass the whole evaluation set as ONE chunk -- chunking defeats the
    vectorisation (13.7x vs 40.1x above).
    """
    return qml.device("default.qubit", wires=N_WIRES)


# ==========================================================================
# QNode factories
# ==========================================================================
def make_sparse_qnode(dev, frozen_values, active_indices,
                      diff_method="parameter-shift"):
    """QNode whose only differentiable weight argument is the ACTIVE subset.

    [FIX-3] REAL sparsity, not simulated sparsity.
    ------------------------------------------------------------------
    The earlier formulation passed one 32-element tensor into the QNode:

        eff = w * mask + tf.stop_gradient(w * (1 - mask))

    PennyLane then marks every derived gate parameter trainable and param_shift
    emits 2N shifted tapes regardless of the mask; TF multiplies the resulting
    VJP by zero afterwards. Gradients were masked correctly, but NO circuit
    execution was saved. Measured, batch = 32:

        activation_rate 1.00 / 0.50 / 0.25  ->  2016 / 2016 / 2016 executions

    Passing the frozen values as plain Python floats makes them NON-trainable
    tape parameters, so param_shift emits exactly 2k + 1 tapes:

        executions = (2k + 1) * B

    Measured against qml.Tracker with zero discrepancy:

        rate    k   measured   (2k+1)B   vs dense
        1.000  28       1824      1824    1.000x
        0.750  21       1376      1376    0.754x
        0.500  14        928       928    0.509x
        0.250   7        480       480    0.263x
        0.125   4        288       288    0.158x

    [FIX-16] diff_method is selectable.
    ------------------------------------------------------------------
    parameter-shift and adjoint are BOTH exact (analytic, not stochastic) in
    the noiseless infinite-shot regime. Measured agreement 3.55e-15 (float64
    machine epsilon ~2.2e-16); at full-arm scale the losses differ by ~1e-8 and
    the accuracy curves are identical to all printed digits.

    Adjoint is ~10.6x faster per step but its execution count is 2B, CONSTANT
    in k -- it derives no benefit from freezing, and it requires statevector
    access, so it is NOT implementable on hardware. Use adjoint to obtain the
    parameter trajectory cheaply; report cost under parameter-shift.

    Note: parameter-shift cannot differentiate broadcast tape parameters
    (PennyLane #4462), so a trainable quantum encoder requires adjoint.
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
# Introspection helper -- reproduces the FIX-2 dead-parameter finding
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