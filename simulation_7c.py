# ==========================================
# 1. SETUP & GPU CONFIGURATION
# ==========================================
import os
import logging
import warnings
import multiprocessing

os.environ['CUDA_VISIBLE_DEVICES'] = '-1'

# Prevent PennyLane/OpenMP from spawning background threads inside Ray workers
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'

# Suppresses TensorFlow C++ backend diagnostic messages.
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# Patches Protobuf incompatibility issues often found in cloud environments.
try:
    from google.protobuf.message_factory import MessageFactory
    def get_message_class(self, descriptor):
        return self.GetMessageClass(descriptor)
    MessageFactory.GetPrototype = get_message_class
except ImportError:
    pass

import numpy as np
import tensorflow as tf

# Restricts TensorFlow inter/intra operation threads to prevent CPU contention
# during massive Ray multiprocessing simulations.
tf.config.threading.set_inter_op_parallelism_threads(1)
tf.config.threading.set_intra_op_parallelism_threads(1)

print("[*] Hardware configured: GPU disabled. Threading locked to 1 CPU core per worker.")

# Filters out expected complex warnings from PennyLane execution.
warnings.filterwarnings("ignore", message=".*complex.*")
class ComplexWarningFilter(logging.Filter):
    def filter(self, record):
        return 'complex' not in record.getMessage()

logger = tf.get_logger()
logger.setLevel(logging.ERROR)
logger.addFilter(ComplexWarningFilter())

# Enforces float32 precision globally to guarantee computational compatibility with PennyLane.
tf.keras.backend.set_floatx('float32')

import flwr as fl
from flwr.common import Context
import pennylane as qml
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from flwr_datasets import FederatedDataset

from src.federated.new_shared_seed import generate_sparse_mask
from src.quantum_models.qnn_7c import create_qnode

# ==========================================
# 2. DATA LOAD & ARCHITECTURE CONSTANTS
# ==========================================
NUM_CLIENTS = 10
N_FEATURES = 784
NUM_CLASSES = 62
QUANTUM_PARAMS = 32

# --- NEW HYBRID ARCHITECTURE DIMS ---
CLASSICAL_FEATURES_DIM = 64
QUANTUM_INPUT_DIM = 4
QUANTUM_OUTPUT_DIM = 3
CONCATENATED_DIM = CLASSICAL_FEATURES_DIM + QUANTUM_OUTPUT_DIM  # 64 + 3 = 67

print("[*] Downloading/Loading FEMNIST via flwr_datasets...")
fds = FederatedDataset(dataset="flwrlabs/femnist", partitioners={"train": NUM_CLIENTS})

# ---------------------------------------------------------
# MENTOR FIX: Parallel Hybrid Architecture Initialization
# ---------------------------------------------------------

temp_fe_class = tf.keras.Sequential([
    tf.keras.layers.Dense(CLASSICAL_FEATURES_DIM, activation=tf.nn.relu, input_shape=(N_FEATURES,))
])
temp_fe_quant = tf.keras.Sequential([
    tf.keras.layers.Dense(QUANTUM_INPUT_DIM, activation=tf.nn.relu, input_shape=(N_FEATURES,))
])
temp_cl = tf.keras.Sequential([
    tf.keras.layers.Dense(NUM_CLASSES, activation=tf.nn.softmax, input_shape=(CONCATENATED_DIM,))
])

dummy_weights = [
    temp_fe_class.layers[0].kernel.numpy().astype(np.float32),
    temp_fe_class.layers[0].bias.numpy().astype(np.float32),
    temp_fe_quant.layers[0].kernel.numpy().astype(np.float32),
    temp_fe_quant.layers[0].bias.numpy().astype(np.float32),
    np.random.uniform(0, 2 * np.pi, QUANTUM_PARAMS).astype(np.float32), 
    temp_cl.layers[0].kernel.numpy().astype(np.float32),
    temp_cl.layers[0].bias.numpy().astype(np.float32)
]

print(f"[*] Server init: Parallel Hybrid Concatenation Model.")
print(f"[*] Classical Features: {CLASSICAL_FEATURES_DIM} | Quantum Features: {QUANTUM_OUTPUT_DIM} | Total Classifier Input: {CONCATENATED_DIM}")

# ==========================================
# 3. METRICS AGGREGATION FUNCTION (SERVER)
# ==========================================
def aggregate_metrics(metrics):
    if not metrics:
        return {}
    
    total_examples = sum([num_examples for num_examples, _ in metrics])
    agg_metrics = {}
    
    for key in metrics[0][1].keys():
        valid_metrics = [(num, m[key]) for num, m in metrics if not np.isnan(m[key])]
        if not valid_metrics:
            agg_metrics[key] = np.nan
            continue
        valid_total = sum([num for num, _ in valid_metrics])
        agg_metrics[key] = sum([val * num for num, val in valid_metrics]) / valid_total
        
    return agg_metrics

# ==========================================
# 4. FLOWER CLIENT
# ==========================================
class FlowerClient(fl.client.NumPyClient):
    def __init__(self, cid, x_train, y_train, x_test, y_test):
        self.cid = cid
        self.x_train = x_train
        self.y_train = y_train
        self.x_test = x_test
        self.y_test = y_test
        self.current_weights = [np.copy(w) for w in dummy_weights]
        
        self.local_qnode = create_qnode()
        self.optimizer = tf.keras.optimizers.Adam(learning_rate=0.001)

        # PERSISTENT DATA PIPELINES
        train_batch_size = 32
        self.train_dataset = tf.data.Dataset.from_tensor_slices((self.x_train, self.y_train))
        self.train_dataset = self.train_dataset.cache()
        self.train_dataset = self.train_dataset.shuffle(buffer_size=len(self.x_train))
        self.train_dataset = self.train_dataset.batch(train_batch_size, drop_remainder=True).repeat().prefetch(tf.data.AUTOTUNE)
        self.train_iterator = iter(self.train_dataset)

        eval_batch_size = 64
        self.test_dataset = tf.data.Dataset.from_tensor_slices((self.x_test, self.y_test))
        self.test_dataset = self.test_dataset.cache()
        self.test_dataset = self.test_dataset.batch(eval_batch_size, drop_remainder=False).prefetch(tf.data.AUTOTUNE)

    def get_parameters(self, config):
        return self.current_weights

    @tf.function(autograph=False)
    def train_step(self, x_batch, y_batch, v_fe_c_k, v_fe_c_b, v_fe_q_k, v_fe_q_b, v_q_full, v_cl_k, v_cl_b, binary_mask, optimizer, global_vars, mu):
        loss_fn = tf.keras.losses.SparseCategoricalCrossentropy()
        
        with tf.GradientTape() as tape:
            # 1. Parallel Feature Extraction
            classical_features = tf.nn.relu(tf.matmul(x_batch, v_fe_c_k) + v_fe_c_b)
            quantum_inputs = tf.nn.relu(tf.matmul(x_batch, v_fe_q_k) + v_fe_q_b)
            
            # 2. Quantum Sparsity Masking
            active_params = v_q_full * binary_mask
            frozen_params = tf.stop_gradient(v_q_full * (1.0 - binary_mask))
            v_q_effective = active_params + frozen_params
            
            # --- PRECISION BRIDGE (START) ---
            # 3. Quantum Circuit Execution
            quantum_inputs_64 = tf.cast(quantum_inputs, tf.float64)
            v_q_effective_64 = tf.cast(v_q_effective, tf.float64)
            
            q_outputs_tuple = self.local_qnode(quantum_inputs_64, v_q_effective_64)
            q_outputs_64 = tf.stack(q_outputs_tuple, axis=1)
            
            q_outputs = tf.cast(q_outputs_64, tf.float32)
            q_outputs = tf.ensure_shape(q_outputs, [None, QUANTUM_OUTPUT_DIM])
            # --- PRECISION BRIDGE (END) ---
            
            # 4. Concatenation 
            merged_features = tf.concat([classical_features, q_outputs], axis=1)
            
            # 5. Final Classification
            logits = tf.nn.softmax(tf.matmul(merged_features, v_cl_k) + v_cl_b)
            y_batch = tf.reshape(y_batch, [-1])
            
            classification_loss = loss_fn(y_batch, logits)

            classification_loss = tf.cast(classification_loss, tf.float32)
        
            # 6. FEDPROX: PROXIMAL TERM CALCULATION
            trainable_vars = [v_fe_c_k, v_fe_c_b, v_fe_q_k, v_fe_q_b, v_q_full, v_cl_k, v_cl_b]
            
            proximal_term = tf.constant(0.0, dtype=tf.float32)
            mu_tensor = tf.constant(mu, dtype=tf.float32)
            
            if mu > 0.0:
                for i in [0, 1, 2, 3, 5, 6]:
                    proximal_term += tf.reduce_sum(tf.square(trainable_vars[i] - global_vars[i]))
                
                q_diff = trainable_vars[4] - global_vars[4]
                proximal_term += tf.reduce_sum(tf.square(q_diff * binary_mask))
            
            total_loss = classification_loss + (mu_tensor / 2.0) * proximal_term
        
        # 7. Gradient Calculation
        grads = tape.gradient(total_loss, trainable_vars)
        
        # 8. Apply Gradients
        optimizer.apply_gradients(zip(grads, trainable_vars))
        
        return total_loss

    def fit(self, parameters, config):
        try:
            server_round = config.get("server_round", 1)
            activation_rate = config.get("activation_rate", 1.0)
            steps_per_round = config.get("local_steps", 100)
            mu = config.get("mu", 0.0)

            w_fe_c_k, w_fe_c_b, w_fe_q_k, w_fe_q_b, w_q, w_cl_k, w_cl_b = parameters
            
            mask, selected_indices = generate_sparse_mask(
                seed=server_round,
                total_params=QUANTUM_PARAMS,
                activation_rate=activation_rate
            )
            
            v_fe_c_k = tf.Variable(w_fe_c_k, dtype=tf.float32)
            v_fe_c_b = tf.Variable(w_fe_c_b, dtype=tf.float32)
            v_fe_q_k = tf.Variable(w_fe_q_k, dtype=tf.float32)
            v_fe_q_b = tf.Variable(w_fe_q_b, dtype=tf.float32)
            v_cl_k = tf.Variable(w_cl_k, dtype=tf.float32)
            v_cl_b = tf.Variable(w_cl_b, dtype=tf.float32)
            v_q_full = tf.Variable(w_q, dtype=tf.float32)
            
            global_vars = [
                tf.constant(w_fe_c_k, dtype=tf.float32),
                tf.constant(w_fe_c_b, dtype=tf.float32),
                tf.constant(w_fe_q_k, dtype=tf.float32),
                tf.constant(w_fe_q_b, dtype=tf.float32),
                tf.constant(w_q, dtype=tf.float32),
                tf.constant(w_cl_k, dtype=tf.float32),
                tf.constant(w_cl_b, dtype=tf.float32)
            ]
            
            mask_array = np.zeros(QUANTUM_PARAMS, dtype=np.float32)
            mask_array[selected_indices] = 1.0
            binary_mask = tf.constant(mask_array, dtype=tf.float32)
            
            with qml.Tracker() as tracker:
                for _ in range(steps_per_round):
                    x_batch, y_batch = next(self.train_iterator)
                    self.train_step(
                        x_batch, y_batch,
                        v_fe_c_k, v_fe_c_b, v_fe_q_k, v_fe_q_b,
                        v_q_full, v_cl_k, v_cl_b,
                        binary_mask, self.optimizer, 
                        global_vars, mu
                    )
            
            updated_full_q = v_q_full.numpy()
            updated_active_q = updated_full_q[selected_indices]
            
            payload_to_send = [
                v_fe_c_k.numpy(), v_fe_c_b.numpy(),
                v_fe_q_k.numpy(), v_fe_q_b.numpy(),
                updated_active_q,  
                v_cl_k.numpy(), v_cl_b.numpy()
            ]
            
            self.current_weights = [
                payload_to_send[0], payload_to_send[1],
                payload_to_send[2], payload_to_send[3],
                updated_full_q,
                payload_to_send[5], payload_to_send[6]
            ]

            executions = tracker.totals.get('executions', 0)
            total_params_sent = sum(w.size for w in payload_to_send)
            payload_kb = (total_params_sent * 4) / 1024 
            print(f"[Client {self.cid}] Uplink: {payload_kb:.2f} KB | Active Rate: {activation_rate*100}% | Execs: {executions}")

            return payload_to_send, len(self.x_train), {"executions": float(executions)}

        except Exception as e:
            import traceback
            print(f"\n[CLIENT {self.cid} CRASH]")
            traceback.print_exc()
            raise e

    def evaluate(self, parameters, config):
        try:
            w_fe_c_k, w_fe_c_b, w_fe_q_k, w_fe_q_b, w_q, w_cl_k, w_cl_b = parameters
            
            v_fe_c_k = tf.constant(w_fe_c_k, dtype=tf.float32)
            v_fe_c_b = tf.constant(w_fe_c_b, dtype=tf.float32)
            v_fe_q_k = tf.constant(w_fe_q_k, dtype=tf.float32)
            v_fe_q_b = tf.constant(w_fe_q_b, dtype=tf.float32)
            v_q = tf.constant(w_q, dtype=tf.float32)
            v_cl_k = tf.constant(w_cl_k, dtype=tf.float32)
            v_cl_b = tf.constant(w_cl_b, dtype=tf.float32)
            
            loss_fn = tf.keras.losses.SparseCategoricalCrossentropy()
            total_loss = 0.0
            all_pred_probs, all_true_labels = [], []

            for x_batch, y_batch in self.test_dataset:
                classical_features = tf.nn.relu(tf.matmul(x_batch, v_fe_c_k) + v_fe_c_b)
                quantum_inputs = tf.nn.relu(tf.matmul(x_batch, v_fe_q_k) + v_fe_q_b)
                
                # --- PRECISION BRIDGE (START) ---
                quantum_inputs_64 = tf.cast(quantum_inputs, tf.float64)
                v_q_64 = tf.cast(v_q, tf.float64)
                
                q_outputs_tuple = self.local_qnode(quantum_inputs_64, v_q_64)
                q_outputs_64 = tf.stack(q_outputs_tuple, axis=1)
                
                q_outputs = tf.cast(q_outputs_64, tf.float32)
                # --- PRECISION BRIDGE (END) ---
                
                merged_features = tf.concat([classical_features, q_outputs], axis=1)
                
                logits = tf.matmul(merged_features, v_cl_k) + v_cl_b
                probs = tf.nn.softmax(logits)
                
                batch_loss = loss_fn(y_batch, probs)
                total_loss += batch_loss.numpy() * len(x_batch)
                
                all_pred_probs.extend(probs.numpy())
                all_true_labels.extend(y_batch.numpy())
                
            y_pred_probs = np.array(all_pred_probs)
            y_pred = np.argmax(y_pred_probs, axis=1)
            y_true = np.array(all_true_labels)
            
            avg_loss = total_loss / len(y_true)
            accuracy = np.mean(y_pred == y_true)
            
            try:
                auc_score = roc_auc_score(y_true, y_pred_probs, multi_class='ovr')
            except ValueError:
                auc_score = np.nan

            f1 = float(f1_score(y_true, y_pred, average='macro', zero_division=0))
            precision = float(precision_score(y_true, y_pred, average='macro', zero_division=0))
            recall = float(recall_score(y_true, y_pred, average='macro', zero_division=0))
            
            metrics_dict = {
                "accuracy": float(accuracy),
                "f1_score": f1,
                "precision": precision,
                "recall": recall,
                "auc": float(auc_score),
                "executions": 0.0
            }

            return float(avg_loss), len(y_true), metrics_dict
            
        except Exception as e:
            import traceback
            print(f"\n[CLIENT {self.cid} CRASH]")
            traceback.print_exc()
            raise e

# ==========================================
# 5. CLIENT FACTORY
# ==========================================
CLIENT_DATA_CACHE = {}

def client_fn(context: Context) -> fl.client.Client:
    # --- RAY WORKER STATE LOCK ---
    # Forces this specific Ray worker process to respect 64-bit precision.
    # This prevents PennyLane from silently downcasting the QNode output back to 
    # float32 before handing it to the C++ graph, fixing the pyfunc_2 mismatch.
    import tensorflow as tf
    tf.keras.backend.set_floatx('float64')
    # -----------------------------

    cid = context.node_config["partition-id"]
    client_id = int(cid)
    
    if client_id not in CLIENT_DATA_CACHE:
        partition = fds.load_partition(client_id, "train")
        partition.set_format("numpy")
        
        X_client = np.array(partition["image"]).reshape(-1, N_FEATURES).astype('float32') / 255.0
        y_client = np.array(partition["character"])
        
        split_idx = int(len(X_client) * 0.8)
        X_train, y_train = X_client[:split_idx], y_client[:split_idx]
        X_test, y_test = X_client[split_idx:], y_client[split_idx:]

        CLIENT_DATA_CACHE[client_id] = (X_train, y_train, X_test, y_test)
    else:
        X_train, y_train, X_test, y_test = CLIENT_DATA_CACHE[client_id]
    
    return FlowerClient(cid, X_train, y_train, X_test, y_test).to_client()

# ==========================================
# 6. SERVER STRATEGY
# ==========================================
class SeedSynchronizedStrategy(fl.server.strategy.FedAvg):
    def __init__(self, activation_rate=1.0, **kwargs):
        super().__init__(**kwargs)
        self.activation_rate = activation_rate
        self.QUANTUM_PARAMS = 32
        self.global_weights = [np.copy(w) for w in dummy_weights]

    def initialize_parameters(self, client_manager):
        return fl.common.ndarrays_to_parameters(self.global_weights)

    def aggregate_fit(self, server_round, results, failures):
        if not results:
            return None, {}

        mask, selected_indices = generate_sparse_mask(
            seed=server_round,
            total_params=self.QUANTUM_PARAMS,
            activation_rate=self.activation_rate
        )

        total_examples = sum([fit_res.num_examples for _, fit_res in results])
        
        agg_fe_c_k = np.zeros_like(self.global_weights[0])
        agg_fe_c_b = np.zeros_like(self.global_weights[1])
        agg_fe_q_k = np.zeros_like(self.global_weights[2])
        agg_fe_q_b = np.zeros_like(self.global_weights[3])
        agg_q_sparse = np.zeros(len(selected_indices), dtype=np.float32) 
        agg_cl_k = np.zeros_like(self.global_weights[5])
        agg_cl_b = np.zeros_like(self.global_weights[6])

        for _, fit_res in results:
            client_arrays = fl.common.parameters_to_ndarrays(fit_res.parameters)
            weight = fit_res.num_examples / total_examples
            
            agg_fe_c_k += client_arrays[0] * weight
            agg_fe_c_b += client_arrays[1] * weight
            agg_fe_q_k += client_arrays[2] * weight
            agg_fe_q_b += client_arrays[3] * weight
            agg_q_sparse += client_arrays[4] * weight  
            agg_cl_k += client_arrays[5] * weight
            agg_cl_b += client_arrays[6] * weight

        self.global_weights[0] = agg_fe_c_k
        self.global_weights[1] = agg_fe_c_b
        self.global_weights[2] = agg_fe_q_k
        self.global_weights[3] = agg_fe_q_b
        self.global_weights[4][selected_indices] = agg_q_sparse 
        self.global_weights[5] = agg_cl_k
        self.global_weights[6] = agg_cl_b
        
        return fl.common.ndarrays_to_parameters(self.global_weights), {}

import argparse
import multiprocessing
import os
import json
from datetime import datetime

class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, tuple):
            return list(obj)
        return super(NumpyEncoder, self).default(obj)

# ==========================================
# 7. START SIMULATION
# ==========================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Simulated Entanglement FQML')
    parser.add_argument('--clients', type=int, default=10, help='Total number of clients')
    
    parser.add_argument('--activation_rate', type=float, default=1.0, help='Activation rate for sparse masking')
    parser.add_argument('--rounds', type=int, default=30, help='Number of federated rounds')
    parser.add_argument('--local_steps', type=int, default=100, help='Fractional steps per round (tau)')

    args, _ = parser.parse_known_args()  

    NUM_CLIENTS = args.clients

    def fit_config(server_round: int):
        return {
            "server_round": server_round,
            "activation_rate": args.activation_rate,
            "local_steps": args.local_steps,
            "mu": 0.1  
        }

    strategy = SeedSynchronizedStrategy(
        activation_rate=args.activation_rate,
        on_fit_config_fn=fit_config,
        fraction_fit=1.0,
        fraction_evaluate=1.0,
        min_fit_clients=2,
        min_evaluate_clients=2,
        min_available_clients=NUM_CLIENTS,
        evaluate_metrics_aggregation_fn=aggregate_metrics
    )
    
    print(f"[*] Starting Flower Simulation (Clients: {NUM_CLIENTS}, Active Params: {args.activation_rate*100}%)")
    
    available_cpus = multiprocessing.cpu_count()
    
    history = fl.simulation.start_simulation(
        client_fn=client_fn,
        num_clients=NUM_CLIENTS,
        config=fl.server.ServerConfig(num_rounds=args.rounds),
        strategy=strategy,
        client_resources={"num_cpus": 2.0, "num_gpus": 0.0},
        ray_init_args={
            "num_cpus": available_cpus,
            "num_gpus": 0.0,            
            "_node_ip_address": "127.0.0.1"
        }
    )

# ==========================================
# 8. AUTOMATIC SAVE TO REPOSITORY
# ==========================================
    BASE_DIR = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd()
    results_dir = os.path.join(BASE_DIR, "qintern2026_results")
    os.makedirs(results_dir, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"results_clients_{NUM_CLIENTS}_rate_{args.activation_rate}_{timestamp}.json"
    filepath = os.path.join(results_dir, filename)
    
    results_dict = {
        "losses_distributed": history.losses_distributed,
        "metrics_distributed": history.metrics_distributed,
        "metrics_centralized": history.metrics_centralized
    }
    
    with open(filepath, 'w') as f:
        json.dump(results_dict, f, indent=4, cls=NumpyEncoder)
        
    print(f"\n[*] SUCCESS: The results have been saved to: {filepath}")