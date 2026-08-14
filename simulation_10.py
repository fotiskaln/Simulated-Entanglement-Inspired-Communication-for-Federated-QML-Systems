# ==========================================================================
# Simulated Entanglement-Inspired Communication for Federated QML Systems
# simulation_7c.py  --  HARDENED REVISION
#
# Changes vs. the previous revision are marked  # [FIX-n]  and explained in
# the accompanying review notes. Read those before running.
# ==========================================================================

import os
import logging
import warnings

# --------------------------------------------------------------------------
# [FIX-1] Worker-safe runtime configuration.
#
# The previous version configured precision and threading at MODULE level.
# Flower/Ray serialise `client_fn` (and everything it closes over) BY VALUE
# with cloudpickle because it lives in __main__ -- the module body is never
# executed inside the ClientAppActor. Consequently
# `tf.keras.backend.set_floatx('float64')` never ran in the workers, Keras
# losses defaulted to float32, and `classification_loss` (float32) could not
# be added to `proximal_term` (float64). That is the reported AddV2 error.
#
# Evidence in your own log: the actors printed the banner from the *imported*
# module qnn_7c.py, but never printed the banner from this module's body.
#
# Everything below is therefore (a) re-applied inside client_fn and
# (b) made dtype-explicit so the code is correct even if floatx is wrong.
# --------------------------------------------------------------------------
def configure_runtime():
    os.environ.setdefault('CUDA_VISIBLE_DEVICES', '-1')
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
    os.environ.setdefault('MKL_NUM_THREADS', '1')
    os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
    import tensorflow as _tf
    _tf.keras.backend.set_floatx('float64')
    try:
        _tf.config.threading.set_inter_op_parallelism_threads(1)
        _tf.config.threading.set_intra_op_parallelism_threads(1)
    except RuntimeError:
        pass  # already initialised in this process
    _tf.get_logger().setLevel(logging.ERROR)


configure_runtime()

import numpy as np
import tensorflow as tf

warnings.filterwarnings("ignore")

DTYPE = tf.float64          # [FIX-1] single explicit source of truth
NP_DTYPE = np.float64

import flwr as fl
from flwr.common import Context
import pennylane as qml
from sklearn.metrics import f1_score, precision_score, recall_score

from src.federated.new_shared_seed import generate_sparse_mask

# ==========================================================================
# 1. ARCHITECTURE CONSTANTS  /  QUANTUM MODEL IMPORT
# ==========================================================================
# The quantum model lives in its own module again. Everything circuit-related
# -- ansatz, device, QNode factories, parameter count, dead-parameter set --
# is defined there and imported here.
#
# Practical note, not merely cosmetic: src/quantum_models/qnn_9c.py is a real
# importable module, so its body DOES execute inside Ray workers. The FIX-1
# bug came from module-level state living in __main__, which cloudpickle
# skips. The quantum module also imports no TensorFlow, so it cannot perturb
# TF global state (dtype policy, threading) at import time.
#
# Re-verify the ansatz whenever you edit the circuit:
#     python -m src.quantum_models.qnn_10SS
# It recomputes the dead-parameter set and asserts it matches DEAD_PARAMS.
from src.quantum_models.qnn_10 import (
    N_QUBITS, N_WIRES, QUANTUM_PARAMS, QUANTUM_INPUT_DIM, QUANTUM_OUTPUT_DIM,
    DEAD_PARAMS, LIVE_PARAMS,
    custom_layer, make_device, make_eval_device, make_sparse_qnode,
    make_eval_qnode,
)

N_FEATURES = 784
NUM_CLASSES = 62
CLASSICAL_FEATURES_DIM = 64
CONCATENATED_DIM = CLASSICAL_FEATURES_DIM + QUANTUM_OUTPUT_DIM


# ==========================================================================
# 3. METRIC AGGREGATION
# ==========================================================================
def aggregate_metrics(metrics):
    if not metrics:
        return {}
    agg = {}
    for key in metrics[0][1].keys():
        valid = [(n, m[key]) for n, m in metrics
                 if m.get(key) is not None and not np.isnan(m[key])]
        if not valid:
            agg[key] = float("nan"); continue
        tot = sum(n for n, _ in valid)
        agg[key] = sum(v * n for n, v in valid) / tot
    return agg


# ==========================================================================
# 4. FLOWER CLIENT
# ==========================================================================
class FlowerClient(fl.client.NumPyClient):

    def __init__(self, cid, x_train, y_train, x_test, y_test, cfg):
        self.cid = cid
        self.cfg = cfg
        self.x_train, self.y_train = x_train, y_train
        self.x_test, self.y_test = x_test, y_test

        self.dev = make_device()
        self.eval_dev = make_eval_device()               # [FIX-27] 40x faster
        self.eval_qnode = make_eval_qnode(self.eval_dev)

        self.diff_method = cfg.get("diff_method", "parameter-shift")
        # [FIX-17] The quantum encoder can only be trained when the diff method
        # supports differentiating broadcast tape parameters. parameter-shift
        # does not (PennyLane #4462); adjoint and backprop do.
        self.train_q_encoder = bool(cfg.get("train_quantum_encoder", False))
        if self.train_q_encoder and self.diff_method == "parameter-shift":
            raise ValueError(
                "--train_quantum_encoder requires --diff_method adjoint. "
                "parameter-shift cannot differentiate broadcast inputs "
                "(PennyLane #4462).")

        self.k_active = max(1, int(round(len(LIVE_PARAMS) * cfg["activation_rate"])))

        # ------------------------------------------------------------------
        # [FIX-4] Persistent variables.
        #
        # Previously a fresh set of tf.Variable objects was constructed inside
        # fit() every round while self.optimizer was constructed once in
        # __init__. Keras 3 optimisers key their slot variables by variable
        # identity: on round 2 apply_gradients would either raise
        # "Unknown variable" or silently rebuild. Either way the stated design
        # goal -- "clients preserve Adam momentum across federated rounds" --
        # was NOT satisfied. Variables are now allocated once and assign()ed.
        # ------------------------------------------------------------------
        rng = np.random.default_rng(1234)
        self.v_fe_c_k = tf.Variable(tf.zeros([N_FEATURES, CLASSICAL_FEATURES_DIM], DTYPE))
        self.v_fe_c_b = tf.Variable(tf.zeros([CLASSICAL_FEATURES_DIM], DTYPE))
        self.v_fe_q_k = tf.Variable(tf.zeros([N_FEATURES, QUANTUM_INPUT_DIM], DTYPE))
        self.v_fe_q_b = tf.Variable(tf.zeros([QUANTUM_INPUT_DIM], DTYPE))
        self.v_cl_k = tf.Variable(tf.zeros([CONCATENATED_DIM, NUM_CLASSES], DTYPE))
        self.v_cl_b = tf.Variable(tf.zeros([NUM_CLASSES], DTYPE))
        self.classical_vars = [self.v_fe_c_k, self.v_fe_c_b,
                               self.v_fe_q_k, self.v_fe_q_b,
                               self.v_cl_k, self.v_cl_b]
        self.global_classical = [tf.Variable(tf.zeros_like(v), trainable=False)
                                 for v in self.classical_vars]

        self.v_q_full = tf.Variable(tf.zeros([QUANTUM_PARAMS], DTYPE))
        self.v_q_active = tf.Variable(tf.zeros([self.k_active], DTYPE))

        self.optimizer = tf.keras.optimizers.Adam(learning_rate=cfg["lr"])

        # ------------------------------------------------------------------
        # [FIX-5] Masked Adam for the quantum vector with per-parameter state.
        #
        # A single Adam over the full 32-vector does NOT give "exactly zero
        # drift" for frozen parameters: even with a zero gradient, Adam still
        # applies m_t/(sqrt(v_t)+eps) from stale momentum, so frozen weights
        # move. The moment buffers and the per-parameter step counter are
        # therefore updated only at active indices, guaranteeing bit-exact
        # invariance of frozen parameters within a round.
        # ------------------------------------------------------------------
        self.m_q = tf.Variable(tf.zeros([QUANTUM_PARAMS], DTYPE), trainable=False)
        self.s_q = tf.Variable(tf.zeros([QUANTUM_PARAMS], DTYPE), trainable=False)
        self.t_q = tf.Variable(tf.zeros([QUANTUM_PARAMS], DTYPE), trainable=False)

        # ------------------------------------------------------------------
        # [FIX-6] Store features in float32 and cast per batch. float64 storage
        # of a 64k x 784 partition is ~400 MB per client; with several clients
        # cached per Ray actor this is a genuine OOM risk on Colab.
        # ------------------------------------------------------------------
        # [FIX-26] The training pipeline is built LAZILY. Flower calls
        # client_fn for every message, so an evaluate round previously paid to
        # construct a tf.data pipeline over the full ~64k x 784 partition
        # (~200 MB copy plus a 10k-element shuffle buffer) that it never used.
        self._train_iterator = None

    @property
    def train_iterator(self):
        if self._train_iterator is None:                       # [FIX-26]
            B = self.cfg["batch_size"]
            ds = tf.data.Dataset.from_tensor_slices(
                (self.x_train.astype(np.float32), self.y_train))
            ds = ds.shuffle(min(len(self.x_train), 10000), seed=int(self.cid) + 7)
            self._train_iterator = iter(ds.batch(B, drop_remainder=True)
                                          .repeat().prefetch(tf.data.AUTOTUNE))
        return self._train_iterator

    # ---------------------------------------------------------------- utils
    def get_parameters(self, config):
        return self._pack_full()

    def _pack_full(self):
        return [self.v_fe_c_k.numpy().astype(np.float32),
                self.v_fe_c_b.numpy().astype(np.float32),
                self.v_fe_q_k.numpy().astype(np.float32),
                self.v_fe_q_b.numpy().astype(np.float32),
                self.v_q_full.numpy().astype(np.float32),
                self.v_cl_k.numpy().astype(np.float32),
                self.v_cl_b.numpy().astype(np.float32)]

    def _load(self, parameters):
        w = parameters
        for var, arr in zip(self.classical_vars,
                            [w[0], w[1], w[2], w[3], w[5], w[6]]):
            var.assign(tf.cast(tf.convert_to_tensor(arr), DTYPE))
        for gvar, arr in zip(self.global_classical,
                             [w[0], w[1], w[2], w[3], w[5], w[6]]):
            gvar.assign(tf.cast(tf.convert_to_tensor(arr), DTYPE))
        self.v_q_full.assign(tf.cast(tf.convert_to_tensor(w[4]), DTYPE))

    # ------------------------------------------------------------- one step
    def _train_step(self, x_batch, y_batch, qnode, idx_tensor, mask_tensor,
                    global_q_active, mu):
        x = tf.cast(x_batch, DTYPE)
        y = tf.reshape(tf.cast(y_batch, tf.int64), [-1])
        self.v_q_active.assign(tf.gather(self.v_q_full, idx_tensor))

        with tf.GradientTape() as tape:
            classical_features = tf.nn.relu(
                tf.matmul(x, self.v_fe_c_k) + self.v_fe_c_b)

            # --------------------------------------------------------------
            # [FIX-7] The quantum encoder output is DETACHED.
            #
            # PennyLane's param_shift transform raises
            #   NotImplementedError: Computing the gradient of broadcasted
            #   tapes with respect to the broadcasted parameters using the
            #   parameter-shift rule ... is not supported  (PennyLane #4462)
            # whenever a batched AngleEmbedding input is itself trainable.
            # With the previous code this is the crash you hit IMMEDIATELY
            # after the dtype error is fixed.
            #
            # Consequence: v_fe_q_k / v_fe_q_b receive no gradient. Path B's
            # encoder is a FIXED random projection. This must be stated in the
            # paper. The alternative (per-sample, non-broadcast tapes) costs
            # ~batch_size x more Python overhead for ~14% more executions.
            # --------------------------------------------------------------
            quantum_inputs = tf.nn.relu(tf.matmul(x, self.v_fe_q_k) + self.v_fe_q_b)
            if not self.train_q_encoder:
                quantum_inputs = tf.stop_gradient(quantum_inputs)

            q_out = tf.stack(qnode(quantum_inputs, self.v_q_active), axis=1)
            q_out = tf.cast(q_out, DTYPE)

            merged = tf.concat([classical_features, q_out], axis=1)
            logits = tf.matmul(merged, self.v_cl_k) + self.v_cl_b

            # [FIX-8] from_logits=True: no softmax->log round trip, no epsilon
            # clipping. Explicit cast so the result cannot be float32.
            ce = tf.nn.sparse_softmax_cross_entropy_with_logits(
                labels=y, logits=logits)
            classification_loss = tf.cast(tf.reduce_mean(ce), DTYPE)

            total_loss = classification_loss
            if mu > 0.0:
                prox = tf.constant(0.0, dtype=DTYPE)
                for v, g in zip(self.classical_vars, self.global_classical):
                    prox += tf.reduce_sum(tf.square(v - g))
                prox += tf.reduce_sum(tf.square(self.v_q_active - global_q_active))
                total_loss = total_loss + tf.cast(mu, DTYPE) / 2.0 * prox

        grads = tape.gradient(total_loss,
                              self.classical_vars + [self.v_q_active])
        g_classical, g_active = grads[:-1], grads[-1]

        g_classical = [tf.zeros_like(v) if g is None else g
                       for g, v in zip(g_classical, self.classical_vars)]
        self.optimizer.apply_gradients(zip(g_classical, self.classical_vars))

        if g_active is not None:
            self._masked_adam(g_active, idx_tensor, mask_tensor)
        return classification_loss

    def _masked_adam(self, g_active, idx_tensor, mask_tensor,
                     b1=0.9, b2=0.999, eps=1e-8):
        lr = tf.cast(self.cfg["lr"], DTYPE)
        g_full = tf.scatter_nd(tf.reshape(idx_tensor, [-1, 1]),
                               g_active, [QUANTUM_PARAMS])
        t_new = self.t_q + mask_tensor
        m_new = b1 * self.m_q + (1.0 - b1) * g_full
        s_new = b2 * self.s_q + (1.0 - b2) * tf.square(g_full)
        t_safe = tf.maximum(t_new, 1.0)
        m_hat = m_new / (1.0 - tf.pow(b1, t_safe))
        s_hat = s_new / (1.0 - tf.pow(b2, t_safe))
        step = lr * m_hat / (tf.sqrt(s_hat) + eps)

        act = mask_tensor > 0.5
        self.m_q.assign(tf.where(act, m_new, self.m_q))
        self.s_q.assign(tf.where(act, s_new, self.s_q))
        self.t_q.assign(tf.where(act, t_new, self.t_q))
        self.v_q_full.assign(tf.where(act, self.v_q_full - step, self.v_q_full))

    # ------------------------------------------------------------------ fit
    def fit(self, parameters, config):
        import time, traceback
        try:
            server_round = config.get("server_round", 1)
            activation_rate = config.get("activation_rate", 1.0)
            steps = config.get("local_steps", 100)
            mu = config.get("mu", 0.0)

            self._load(parameters)

            # [FIX-9] Deterministic, SORTED index order. Client and server both
            # derive indices from the same seed; if generate_sparse_mask ever
            # returns an unsorted or set-ordered array, the client's k-vector
            # and the server's scatter target silently permute. Sorting on both
            # sides makes the contract explicit.
            _, sel = generate_sparse_mask(seed=server_round,
                                          total_params=len(LIVE_PARAMS),
                                          activation_rate=activation_rate)
            sel = np.sort(np.asarray(sel).astype(np.int64))
            idx = np.sort(LIVE_PARAMS[sel])[: self.k_active]
            if len(idx) < self.k_active:            # pad defensively
                extra = np.setdiff1d(LIVE_PARAMS, idx)[: self.k_active - len(idx)]
                idx = np.sort(np.concatenate([idx, extra]))

            idx_tensor = tf.constant(idx, dtype=tf.int32)
            mask_np = np.zeros(QUANTUM_PARAMS, dtype=NP_DTYPE)
            mask_np[idx] = 1.0
            mask_tensor = tf.constant(mask_np, dtype=DTYPE)

            frozen_vals = self.v_q_full.numpy()
            qnode = make_sparse_qnode(self.dev, frozen_vals, idx,
                                      diff_method=self.diff_method)
            global_q_active = tf.constant(frozen_vals[idx], dtype=DTYPE)

            q_before = self.v_q_full.numpy().copy()
            losses = []
            t0 = time.time()
            with qml.Tracker(self.dev) as tracker:
                for _ in range(steps):
                    xb, yb = next(self.train_iterator)
                    losses.append(float(self._train_step(
                        xb, yb, qnode, idx_tensor, mask_tensor,
                        global_q_active, mu)))
            wall = time.time() - t0

            # [FIX-10] Assert the invariant the paper claims, every round.
            frozen_mask = mask_np < 0.5
            drift = float(np.max(np.abs(
                self.v_q_full.numpy()[frozen_mask] - q_before[frozen_mask]))) \
                if frozen_mask.any() else 0.0
            assert drift == 0.0, f"frozen-parameter drift detected: {drift}"

            payload = [self.v_fe_c_k.numpy().astype(np.float32),
                       self.v_fe_c_b.numpy().astype(np.float32),
                       self.v_fe_q_k.numpy().astype(np.float32),
                       self.v_fe_q_b.numpy().astype(np.float32),
                       self.v_q_full.numpy()[idx].astype(np.float32),
                       self.v_cl_k.numpy().astype(np.float32),
                       self.v_cl_b.numpy().astype(np.float32)]

            execs = tracker.totals.get("executions", 0)
            kb = sum(w.size for w in payload) * 4 / 1024

            # [FIX-18] Report the MEASURED executions of whatever diff method
            # actually ran, AND the analytic parameter-shift cost, separately
            # and unambiguously. Under adjoint the measured value is 2*B per
            # step and constant in k -- it is NOT a cost result. The hardware-
            # relevant number is the parameter-shift count, which is exact:
            #     executions = (2k + 1) * B * steps
            # Confirmed against qml.Tracker with zero discrepancy; see
            # --cost_probe.
            ps_analytic = (2 * len(idx) + 1) * self.cfg["batch_size"] * steps
            print(f"[C{self.cid} R{server_round}] loss {np.mean(losses[-10:]):.4f} "
                  f"| k={len(idx)} | {self.diff_method} execs={execs} "
                  f"| param-shift equiv={ps_analytic} | {wall:.1f}s "
                  f"({wall/max(steps,1):.2f}s/step) | uplink {kb:.1f} KB",
                  flush=True)

            return payload, len(self.x_train), {
                "train_loss": float(np.mean(losses[-10:])),
                "executions_measured": float(execs),
                "executions_paramshift_analytic": float(ps_analytic),
                "uplink_kb": float(kb),
                "fit_seconds": float(wall),
                "frozen_drift": drift,
            }
        except Exception:
            print(f"\n[CLIENT {self.cid} CRASH]"); traceback.print_exc(); raise

    # ------------------------------------------------------------- evaluate
    def evaluate(self, parameters, config):
        import traceback
        try:
            self._load(parameters)
            n_max = int(config.get("eval_samples", 2000))
            xt = self.x_test[:n_max].astype(np.float64)
            yt = self.y_test[:n_max]

            W = self.v_q_full.numpy()
            fe_c_k = self.v_fe_c_k.numpy(); fe_c_b = self.v_fe_c_b.numpy()
            fe_q_k = self.v_fe_q_k.numpy(); fe_q_b = self.v_fe_q_b.numpy()
            cl_k = self.v_cl_k.numpy(); cl_b = self.v_cl_b.numpy()

            # [FIX-27] ONE chunk, not 256-sample chunks: default.qubit
            # vectorises the whole broadcast dimension into a single
            # (batch, 16) statevector. Chunking throws that away (13.7x vs
            # 40.1x measured).
            cf = np.maximum(xt @ fe_c_k + fe_c_b, 0.0)
            qi = np.maximum(xt @ fe_q_k + fe_q_b, 0.0)
            qo = np.stack(self.eval_qnode(qi, W), axis=1)
            logits = np.concatenate([cf, qo], axis=1) @ cl_k + cl_b
            logits -= logits.max(axis=1, keepdims=True)
            e = np.exp(logits)
            probs = e / e.sum(axis=1, keepdims=True)

            eps = 1e-12
            loss = float(-np.mean(np.log(probs[np.arange(len(yt)), yt] + eps)))
            pred = probs.argmax(axis=1)
            acc = float(np.mean(pred == yt))

            return loss, len(yt), {
                "accuracy": acc,
                "f1_score": float(f1_score(yt, pred, average="macro", zero_division=0)),
                "precision": float(precision_score(yt, pred, average="macro", zero_division=0)),
                "recall": float(recall_score(yt, pred, average="macro", zero_division=0)),
            }
            # [FIX-11] roc_auc_score(multi_class='ovr') was raising ValueError on
            # essentially every call (62 columns vs. fewer classes present in
            # y_true) and silently returning NaN. Removed rather than faked.
        except Exception:
            print(f"\n[CLIENT {self.cid} EVAL CRASH]"); traceback.print_exc(); raise


# ==========================================================================
# 5. DATA + CLIENT FACTORY
# ==========================================================================
_FDS = None
CLIENT_DATA_CACHE = {}
CLIENT_CACHE = {}


def get_fds(num_clients, partitioning, alpha):
    """[FIX-12] partitioners={"train": N} yields an IidPartitioner.

    The previous code therefore trained on an IID split while the paper claims
    to address "severe statistical heterogeneity (Client Drift) caused by
    FEMNIST's Non-IID distribution". FedProx vs FedAvg is untestable under an
    IID partition -- the proximal term has nothing to correct. This is the
    single most damaging methodological defect in the previous revision.
    """
    global _FDS
    if _FDS is None:
        from flwr_datasets import FederatedDataset
        if partitioning == "dirichlet":
            from flwr_datasets.partitioner import DirichletPartitioner
            part = DirichletPartitioner(num_partitions=num_clients,
                                        partition_by="character",
                                        alpha=alpha, min_partition_size=200,
                                        self_balancing=False, seed=42)
        elif partitioning == "natural":
            from flwr_datasets.partitioner import NaturalIdPartitioner
            part = NaturalIdPartitioner(partition_by="writer_id")
        else:
            part = num_clients          # IID -- baseline arm only
        _FDS = FederatedDataset(dataset="flwrlabs/femnist",
                                partitioners={"train": part})
    return _FDS


def make_client_fn(cfg):
    def client_fn(context: Context) -> fl.client.Client:
        configure_runtime()                       # [FIX-1] re-apply in worker
        cid = int(context.node_config["partition-id"])
        if cid not in CLIENT_DATA_CACHE:
            fds = get_fds(cfg["num_clients"], cfg["partitioning"], cfg["alpha"])
            p = fds.load_partition(cid, "train")
            p.set_format("numpy")
            X = np.asarray(p["image"]).reshape(-1, N_FEATURES).astype(np.float32) / 255.0
            y = np.asarray(p["character"]).astype(np.int64)
            rng = np.random.default_rng(cid)
            perm = rng.permutation(len(X))
            X, y = X[perm], y[perm]
            s = int(len(X) * 0.8)
            xtr_, ytr_, xte_, yte_ = X[:s], y[:s], X[s:], y[s:]
            # [FIX-15] Wall-clock is set by local_steps, not by dataset size.
            # Capping the local training set converts the same compute budget
            # into more epochs per client. Test split is left untouched.
            cap = int(cfg.get("max_train_samples", 0) or 0)
            if cap > 0 and len(xtr_) > cap:
                xtr_, ytr_ = xtr_[:cap], ytr_[:cap]
            CLIENT_DATA_CACHE[cid] = (xtr_, ytr_, xte_, yte_)
        # ------------------------------------------------------------------
        # [FIX-25] Persist the client OBJECT across rounds.
        #
        # Flower calls client_fn for EVERY message (verified in
        # flwr.client.message_handler.handle_legacy_message_from_msgtype:
        # `client = client_fn(context)`), i.e. once per fit and once per
        # evaluate, every round. Without this cache a fresh FlowerClient was
        # built each time, which had two consequences:
        #
        #   1. PERFORMANCE: every call reconstructed the tf.Variables, the
        #      PennyLane device and the tf.data pipeline. Combined with
        #      FIX-26 this is the bulk of the evaluation cost.
        #   2. CORRECTNESS: the Adam optimiser was recreated every round, so
        #      the momentum buffers (m_t, v_t) were reset. The design goal
        #      "clients preserve momentum persistently across federated
        #      rounds" was therefore NOT satisfied, even after FIX-4 made the
        #      variable identities stable within a client.
        #
        # NOTE for the paper: caching client state makes this a STATEFUL,
        # cross-silo setting. It does not transfer to cross-device FL, where
        # clients are sampled and hold no state between rounds. Declare it.
        # ------------------------------------------------------------------
        key = (cid, cfg["activation_rate"], cfg["diff_method"])
        if key not in CLIENT_CACHE:
            xtr, ytr, xte, yte = CLIENT_DATA_CACHE[cid]
            CLIENT_CACHE[key] = FlowerClient(cid, xtr, ytr, xte, yte, cfg)
        return CLIENT_CACHE[key].to_client()
    return client_fn


# ==========================================================================
# 6. SERVER STRATEGY
# ==========================================================================
class SeedSynchronizedStrategy(fl.server.strategy.FedAvg):
    def __init__(self, init_weights, activation_rate, k_active,
                 results_dir, eval_every=1, num_rounds=1, **kwargs):
        super().__init__(**kwargs)
        self.activation_rate = activation_rate
        self.k_active = k_active
        self.global_weights = [np.copy(w) for w in init_weights]
        self.results_dir = results_dir
        self.eval_every = max(1, int(eval_every))
        self.num_rounds = int(num_rounds)
        self.log = {"fit": {}, "eval": {}}

    # ------------------------------------------------------------------
    # [FIX-21] Evaluation dominated wall-clock once adjoint made fit cheap:
    # 1921 s of 3212 s (60%) over 20 rounds. Skipping intermediate rounds
    # returns that time to training. The final round always evaluates, so the
    # reported end-point is never an extrapolation.
    # ------------------------------------------------------------------
    def configure_evaluate(self, server_round, parameters, client_manager):
        if server_round % self.eval_every != 0 and server_round != self.num_rounds:
            return []
        return super().configure_evaluate(server_round, parameters, client_manager)

    def initialize_parameters(self, client_manager):
        return fl.common.ndarrays_to_parameters(self.global_weights)

    def _indices(self, server_round):
        _, sel = generate_sparse_mask(seed=server_round,
                                      total_params=len(LIVE_PARAMS),
                                      activation_rate=self.activation_rate)
        sel = np.sort(np.asarray(sel).astype(np.int64))
        idx = np.sort(LIVE_PARAMS[sel])[: self.k_active]
        if len(idx) < self.k_active:
            extra = np.setdiff1d(LIVE_PARAMS, idx)[: self.k_active - len(idx)]
            idx = np.sort(np.concatenate([idx, extra]))
        return idx

    def aggregate_fit(self, server_round, results, failures):
        if failures:
            print(f"[SERVER] round {server_round}: {len(failures)} client failure(s)")
        if not results:
            return None, {}
        idx = self._indices(server_round)
        total = sum(fr.num_examples for _, fr in results)
        acc = [np.zeros_like(w) for w in self.global_weights]
        acc[4] = np.zeros(len(idx), dtype=np.float32)

        for _, fr in results:
            arrs = fl.common.parameters_to_ndarrays(fr.parameters)
            wgt = fr.num_examples / total
            for j in [0, 1, 2, 3, 5, 6]:
                acc[j] += arrs[j] * wgt
            acc[4] += arrs[4] * wgt

        for j in [0, 1, 2, 3, 5, 6]:
            self.global_weights[j] = acc[j]
        self.global_weights[4][idx] = acc[4]     # frozen entries untouched

        m = aggregate_metrics([(fr.num_examples, fr.metrics) for _, fr in results])
        self.log["fit"][server_round] = m
        self._checkpoint(server_round)
        return fl.common.ndarrays_to_parameters(self.global_weights), m

    def aggregate_evaluate(self, server_round, results, failures):
        if not results:                       # skipped round -> nothing to log
            return None, {}
        loss, m = super().aggregate_evaluate(server_round, results, failures)
        self.log["eval"][server_round] = {"loss": loss, **(m or {})}
        print(f"[SERVER] round {server_round}: {self.log['eval'][server_round]}",
              flush=True)
        self._checkpoint(server_round)
        return loss, m

    def _checkpoint(self, server_round):
        """[FIX-13] Per-round durable state. Previously nothing was written
        until the simulation finished; a Colab disconnect at round 18/20
        destroyed the entire run."""
        import json
        os.makedirs(self.results_dir, exist_ok=True)
        np.savez(os.path.join(self.results_dir, "global_weights.npz"),
                 *self.global_weights)
        with open(os.path.join(self.results_dir, "history.json"), "w") as f:
            json.dump({"round": server_round,
                       "activation_rate": self.activation_rate,
                       "k_active": int(self.k_active),
                       "fit": self.log["fit"], "eval": self.log["eval"]},
                      f, indent=2, default=float)


# ==========================================================================
# 7. ENTRY POINT
# ==========================================================================
if __name__ == "__main__":
    import argparse, json, multiprocessing, time
    from datetime import datetime

    ap = argparse.ArgumentParser()
    ap.add_argument("--clients", type=int, default=10)
    ap.add_argument("--rounds", type=int, default=15)
    ap.add_argument("--local_steps", type=int, default=50)
    ap.add_argument("--activation_rate", type=float, default=1.0)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=0.001)
    ap.add_argument("--mu", type=float, default=0.1)
    ap.add_argument("--eval_samples", type=int, default=2000)
    ap.add_argument("--eval_every", type=int, default=1,
                    help="[FIX-21] evaluate every N rounds. The final round "
                         "always evaluates.")
    ap.add_argument("--partitioning", choices=["dirichlet", "natural", "iid"],
                    default="dirichlet")
    ap.add_argument("--alpha", type=float, default=0.3)
    ap.add_argument("--max_train_samples", type=int, default=0,
                    help="Cap local training samples per client (0 = no cap). "
                         "Does not change wall-clock; increases epochs/round.")
    ap.add_argument("--cpus_per_client", type=float, default=1.0)
    ap.add_argument("--tag", type=str, default="")
    ap.add_argument("--diff_method", choices=["parameter-shift", "adjoint"],
                    default="parameter-shift",
                    help="parameter-shift = hardware-realisable cost model. "
                         "adjoint = exact, ~5-17x faster, simulator-only; use "
                         "for ACCURACY experiments and report cost separately.")
    ap.add_argument("--train_quantum_encoder", action="store_true",
                    help="Un-freeze v_fe_q_k/b (Path B encoder). Requires "
                         "--diff_method adjoint. Do NOT enable this in the "
                         "adjoint-vs-parameter-shift equivalence run.")
    ap.add_argument("--profile", action="store_true",
                    help="Time one client for local_steps and extrapolate, then exit.")
    ap.add_argument("--cost_probe", action="store_true",
                    help="Measure parameter-shift circuit executions vs "
                         "activation_rate and check against (2k+1)*B. Seconds.")
    ap.add_argument("--verify_gradients", action="store_true",
                    help="Check parameter-shift vs adjoint gradient agreement.")
    args, _ = ap.parse_known_args()

    cfg = {"num_clients": args.clients, "activation_rate": args.activation_rate,
           "batch_size": args.batch_size, "lr": args.lr,
           "partitioning": args.partitioning, "alpha": args.alpha,
           "max_train_samples": args.max_train_samples,
           "diff_method": args.diff_method,
           "train_quantum_encoder": args.train_quantum_encoder}
    k_active = max(1, int(round(len(LIVE_PARAMS) * args.activation_rate)))

    rng = np.random.default_rng(0)
    def glorot(a, b):
        lim = np.sqrt(6.0 / (a + b))
        return rng.uniform(-lim, lim, (a, b)).astype(np.float32)

    init_weights = [
        glorot(N_FEATURES, CLASSICAL_FEATURES_DIM),
        np.zeros(CLASSICAL_FEATURES_DIM, np.float32),
        glorot(N_FEATURES, QUANTUM_INPUT_DIM),
        np.zeros(QUANTUM_INPUT_DIM, np.float32),
        rng.uniform(0, 2 * np.pi, QUANTUM_PARAMS).astype(np.float32),
        glorot(CONCATENATED_DIM, NUM_CLASSES),
        np.zeros(NUM_CLASSES, np.float32),
    ]

    BASE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = f"c{args.clients}_r{args.rounds}_t{args.local_steps}_" \
               f"ar{args.activation_rate}_{args.partitioning}" \
               f"_n{args.max_train_samples or 'full'}" \
               f"_{'adj' if args.diff_method == 'adjoint' else 'ps'}" \
               f"{'_qenc' if args.train_quantum_encoder else ''}" \
               f"{args.tag}_{stamp}"
    results_dir = os.path.join(BASE, "qintern2026_results", run_name)
    os.makedirs(results_dir, exist_ok=True)
    with open(os.path.join(results_dir, "config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    print(f"[*] run={run_name}")
    print(f"[*] live params={len(LIVE_PARAMS)} (dead: {DEAD_PARAMS.tolist()}) "
          f"| k_active={k_active} | predicted execs/step="
          f"{(2*k_active+1)*args.batch_size}")

    # ------------------------------------------------------------------
    # [FIX-19] COST EXPERIMENT. Circuit-execution count under parameter-shift
    # is DETERMINISTIC in (k, B) -- no stochasticity, no data dependence, no
    # parameter dependence. A handful of steps therefore establishes it as
    # firmly as a full training run. This is what licenses training the
    # accuracy experiments under adjoint.
    # ------------------------------------------------------------------
    if args.cost_probe:
        dev = make_device()
        B = args.batch_size
        xb = tf.constant(rng.random((B, QUANTUM_INPUT_DIM)), dtype=DTYPE)
        w0 = rng.random(QUANTUM_PARAMS)
        head = tf.constant(rng.random((QUANTUM_OUTPUT_DIM, 1)))
        rows = []
        print(f"\n{'rate':>6} {'k':>3} {'measured':>10} {'(2k+1)*B':>10} "
              f"{'match':>6} {'s/step':>8} {'exec/step vs dense':>19}")
        base = None
        for rate in [1.0, 0.75, 0.5, 0.25, 0.125]:
            k = max(1, int(round(len(LIVE_PARAMS) * rate)))
            aidx = np.sort(LIVE_PARAMS[:k])
            act = tf.Variable(w0[aidx], dtype=DTYPE)
            qn = make_sparse_qnode(dev, w0, aidx, diff_method="parameter-shift")
            t0 = time.time()
            with qml.Tracker(dev) as tr:
                with tf.GradientTape() as tp:
                    o = tf.stack(qn(xb, act), axis=1)
                    L = tf.reduce_sum(tf.matmul(tf.cast(o, DTYPE), head))
                tp.gradient(L, act)
            dt = time.time() - t0
            meas = tr.totals.get("executions", 0)
            pred = (2 * k + 1) * B
            base = base or meas
            rows.append({"activation_rate": rate, "k_active": k,
                         "executions_measured": int(meas),
                         "executions_predicted": int(pred),
                         "seconds_per_step": dt,
                         "relative_to_dense": meas / base})
            print(f"{rate:>6} {k:>3} {meas:>10d} {pred:>10d} "
                  f"{'OK' if meas == pred else 'MISMATCH':>6} {dt:>8.3f} "
                  f"{meas/base:>18.3f}x")
        with open(os.path.join(results_dir, "cost_probe.json"), "w") as f:
            json.dump({"batch_size": B, "live_params": int(len(LIVE_PARAMS)),
                       "rows": rows}, f, indent=2)
        print(f"\n[*] written to {results_dir}/cost_probe.json")
        raise SystemExit(0)

    # ------------------------------------------------------------------
    # [FIX-20] EQUIVALENCE EXPERIMENT. Both methods are exact, so agreement
    # should be at machine precision (~1e-14). This is the empirical
    # justification for the methodological split; put the table in the paper.
    # ------------------------------------------------------------------
    if args.verify_gradients:
        dev = make_device()
        B = args.batch_size
        xb = tf.constant(rng.random((B, QUANTUM_INPUT_DIM)), dtype=DTYPE)
        w0 = rng.random(QUANTUM_PARAMS)
        head = tf.constant(rng.random((QUANTUM_OUTPUT_DIM, 1)))
        rows = []
        print(f"\n{'rate':>6} {'k':>3} {'max|d_ps - d_adj|':>19} "
              f"{'rel.err':>10} {'t_ps':>8} {'t_adj':>8} {'speedup':>8}")
        for rate in [1.0, 0.5, 0.25]:
            k = max(1, int(round(len(LIVE_PARAMS) * rate)))
            aidx = np.sort(LIVE_PARAMS[:k])
            res = {}
            for dm in ["parameter-shift", "adjoint"]:
                act = tf.Variable(w0[aidx], dtype=DTYPE)
                qn = make_sparse_qnode(dev, w0, aidx, diff_method=dm)
                t0 = time.time()
                with tf.GradientTape() as tp:
                    o = tf.stack(qn(xb, act), axis=1)
                    L = tf.reduce_sum(tf.matmul(tf.cast(o, DTYPE), head))
                res[dm] = (tp.gradient(L, act).numpy(), time.time() - t0)
            gp, tps = res["parameter-shift"]; ga, tad = res["adjoint"]
            absd = float(np.max(np.abs(gp - ga)))
            rel = absd / max(float(np.max(np.abs(gp))), 1e-30)
            rows.append({"activation_rate": rate, "k_active": k,
                         "max_abs_diff": absd, "max_rel_diff": rel,
                         "t_parameter_shift": tps, "t_adjoint": tad,
                         "speedup": tps / tad})
            print(f"{rate:>6} {k:>3} {absd:>19.2e} {rel:>10.2e} "
                  f"{tps:>8.3f} {tad:>8.3f} {tps/tad:>7.1f}x")
        worst = max(r["max_abs_diff"] for r in rows)
        print(f"\n[*] worst-case disagreement: {worst:.2e} "
              f"({'PASS' if worst < 1e-9 else 'FAIL'} at 1e-9)")
        with open(os.path.join(results_dir, "gradient_equivalence.json"), "w") as f:
            json.dump(rows, f, indent=2)
        raise SystemExit(0)

    # -------------------------------------------------- profiling short-cut
    if args.profile:
        class _Ctx:
            node_config = {"partition-id": 0}
        cfn = make_client_fn(cfg)
        c = cfn(_Ctx())._numpy_client
        t0 = time.time()
        c.fit(init_weights, {"server_round": 1,
                             "activation_rate": args.activation_rate,
                             "local_steps": args.local_steps, "mu": args.mu})
        dt = time.time() - t0
        P = max(1, int(multiprocessing.cpu_count() // args.cpus_per_client))
        est = args.rounds * np.ceil(args.clients / P) * dt
        print(f"\n[PROFILE] one client-round = {dt:.1f}s "
              f"({dt/args.local_steps:.2f}s/step)")
        print(f"[PROFILE] parallel actors P={P}")
        print(f"[PROFILE] estimated fit wall-clock = {est/3600:.2f} h "
              f"(evaluation excluded)")
        raise SystemExit(0)

    def fit_config(server_round):
        return {"server_round": server_round,
                "activation_rate": args.activation_rate,
                "local_steps": args.local_steps, "mu": args.mu}

    def eval_config(server_round):
        return {"server_round": server_round, "eval_samples": args.eval_samples}

    strategy = SeedSynchronizedStrategy(
        init_weights=init_weights,
        activation_rate=args.activation_rate,
        k_active=k_active,
        results_dir=results_dir,
        eval_every=args.eval_every,
        num_rounds=args.rounds,
        on_fit_config_fn=fit_config,
        on_evaluate_config_fn=eval_config,
        fraction_fit=1.0, fraction_evaluate=1.0,
        min_fit_clients=args.clients, min_evaluate_clients=args.clients,
        min_available_clients=args.clients,
        evaluate_metrics_aggregation_fn=aggregate_metrics,
        fit_metrics_aggregation_fn=aggregate_metrics,
    )

    # [FIX-14] cpus_per_client=1.0. Each client is single-threaded by
    # construction (OMP_NUM_THREADS=1, TF intra/inter=1), so reserving 2 CPUs
    # per actor halved the actor pool and therefore halved throughput.
    fl.simulation.start_simulation(
        client_fn=make_client_fn(cfg),
        num_clients=args.clients,
        config=fl.server.ServerConfig(num_rounds=args.rounds),
        strategy=strategy,
        client_resources={"num_cpus": args.cpus_per_client, "num_gpus": 0.0},
        ray_init_args={"num_cpus": multiprocessing.cpu_count(),
                       "num_gpus": 0, "include_dashboard": False},
    )
    print(f"\n[*] results in {results_dir}")