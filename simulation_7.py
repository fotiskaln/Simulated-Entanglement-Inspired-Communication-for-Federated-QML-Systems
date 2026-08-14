# ==========================================
# 1. SETUP & GPU CONFIGURATION
# ==========================================
import os
import logging
import warnings
import multiprocessing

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

# Allows PennyLane to unstack TensorFlow tensors correctly.
import autoray
autoray.autoray._FUNCS[('tensorflow', 'unstack')] = tf.unstack

# Configures dynamic GPU memory growth to prevent Ray out-of-memory errors on T4 GPUs.
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print(f"[*] Detected GPU: {gpus[0].name}. Dynamic Memory Growth Enabled.")
    except RuntimeError as e:
        print(e)
else:
    print("[!] No GPU detected. Running on CPU.")

# Restricts TensorFlow inter/intra operation threads to prevent CPU contention.
tf.config.threading.set_inter_op_parallelism_threads(1)
tf.config.threading.set_intra_op_parallelism_threads(1)

# Filters out expected complex128 typecasting warnings from PennyLane execution.
warnings.filterwarnings("ignore", message=".*complex128.*")
class ComplexWarningFilter(logging.Filter):
    def filter(self, record):
        return 'complex128 to an incompatible dtype float64' not in record.getMessage()

logger = tf.get_logger()
logger.setLevel(logging.ERROR)
logger.addFilter(ComplexWarningFilter())

# Enforces float64 precision globally to guarantee computational compatibility with PennyLane.
tf.keras.backend.set_floatx('float64')

import flwr as fl
from flwr.common import Context
import pennylane as qml
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from flwr_datasets import FederatedDataset

from src.federated.new_shared_seed import generate_sparse_mask
from src.quantum_models.qnn_pennylane import create_qnode
# We remove build_feature_extractor and build_classifier imports because 
# we will construct the parallel classical paths natively here for clarity.

# ==========================================
# 2. DATA LOAD & ARCHITECTURE CONSTANTS
# ==========================================
NUM_CLIENTS = 10
N_FEATURES = 784  
NUM_CLASSES = 62  
QUANTUM_PARAMS = 32

# --- NEW HYBRID ARCHITECTURE DIMS ---
# The large classical feature vector that bypasses the quantum bottleneck
CLASSICAL_FEATURES_DIM = 64  
# The small feature vector that acts as input for the Quantum Circuit (depends on n_qubits)
QUANTUM_INPUT_DIM = 4  
# The output size of the Quantum Circuit (3 expectation values)
QUANTUM_OUTPUT_DIM = 3  
# The concatenated final representation that goes into the Classifier
CONCATENATED_DIM = CLASSICAL_FEATURES_DIM + QUANTUM_OUTPUT_DIM  # 64 + 3 = 67

print("[*] Downloading/Loading FEMNIST via flwr_datasets...")
fds = FederatedDataset(dataset="flwrlabs/femnist", partitioners={"train": NUM_CLIENTS})

# ---------------------------------------------------------
# MENTOR FIX: Parallel Hybrid Architecture Initialization
# We manually instantiate the dense layers to extract weights 
# for the dual-path architecture.
# ---------------------------------------------------------

# 1. Wide Classical Path (Bypasses Quantum Circuit)
temp_fe_class = tf.keras.Sequential([
    tf.keras.layers.Dense(CLASSICAL_FEATURES_DIM, activation=tf.nn.relu, input_shape=(N_FEATURES,))
])
# 2. Narrow Quantum Input Path (Feeds the Quantum Circuit)
temp_fe_quant = tf.keras.Sequential([
    tf.keras.layers.Dense(QUANTUM_INPUT_DIM, activation=tf.nn.relu, input_shape=(N_FEATURES,))
])
# 3. Final Classifier (Takes the concatenated 67-dimensional vector)
temp_cl = tf.keras.Sequential([
    tf.keras.layers.Dense(NUM_CLASSES, activation=tf.nn.softmax, input_shape=(CONCATENATED_DIM,))
])

# Initializes the global weights array. We now have 7 weight tensors instead of 5.
dummy_weights = [
    temp_fe_class.layers[0].kernel.numpy().astype(np.float64),  # 0: Classical Path Kernel (784x64)
    temp_fe_class.layers[0].bias.numpy().astype(np.float64),    # 1: Classical Path Bias (64)
    temp_fe_quant.layers[0].kernel.numpy().astype(np.float64),  # 2: Quantum Path Kernel (784x4)
    temp_fe_quant.layers[0].bias.numpy().astype(np.float64),    # 3: Quantum Path Bias (4)
    np.random.uniform(0, 2 * np.pi, QUANTUM_PARAMS).astype(np.float64), # 4: Quantum Circuit Params (32)
    temp_cl.layers[0].kernel.numpy().astype(np.float64),        # 5: Classifier Kernel (67x62)
    temp_cl.layers[0].bias.numpy().astype(np.float64)           # 6: Classifier Bias (62)
] 

print(f"[*] Server init: Parallel Hybrid Concatenation Model.")
print(f"[*] Classical Features: {CLASSICAL_FEATURES_DIM} | Quantum Features: {QUANTUM_OUTPUT_DIM} | Total Classifier Input: {CONCATENATED_DIM}")


# ==========================================
# 3. METRICS AGGREGATION FUNCTION (SERVER)
# ==========================================
def aggregate_metrics(metrics):
    """
    Aggregates validation metrics received from federated clients using a weighted average based on sample size.
    """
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
    """
    Implements a stateless federated client optimized for parallel hybrid quantum-classical execution.
    """
    def __init__(self, cid, x_train, y_train, x_test, y_test):
        self.cid = cid
        self.x_train = x_train
        self.y_train = y_train
        self.x_test = x_test
        self.y_test = y_test
        self.current_weights = [np.copy(w) for w in dummy_weights]
        
        self.local_qnode = create_qnode()

        # ==========================================
        # PERSISTENT DATA PIPELINES
        # ==========================================
        train_batch_size = 32
        self.train_dataset = tf.data.Dataset.from_tensor_slices((self.x_train, self.y_train))
        self.train_dataset = self.train_dataset.cache() 
        self.train_dataset = self.train_dataset.shuffle(buffer_size=len(self.x_train))
        self.train_dataset = self.train_dataset.batch(train_batch_size, drop_remainder=True).repeat().prefetch(tf.data.AUTOTUNE)
        self.train_iterator = iter(self.train_dataset)

        eval_batch_size = 64
        self.test_dataset = tf.data.Dataset.from_tensor_slices((self.x_test, self.y_test))
        self.test_dataset = self.test_dataset.cache()
        # MENTOR FIX 1: drop_remainder=False for statistically valid evaluation!
        self.test_dataset = self.test_dataset.batch(eval_batch_size, drop_remainder=False).prefetch(tf.data.AUTOTUNE)

    def get_parameters(self, config):
        return self.current_weights

    @tf.function(autograph=False)
    def train_step(self, x_batch, y_batch, v_fe_c_k, v_fe_c_b, v_fe_q_k, v_fe_q_b, v_q_full, v_cl_k, v_cl_b, binary_mask, optimizer, global_vars, mu):
        """
        Executes a single training step using the Parallel Hybrid Concatenation architecture.
        Includes FedProx proximal term for Non-IID data stabilization.
        """
        loss_fn = tf.keras.losses.SparseCategoricalCrossentropy()
        
        with tf.GradientTape() as tape:
            # 1. Parallel Feature Extraction
            classical_features = tf.nn.relu(tf.matmul(x_batch, v_fe_c_k) + v_fe_c_b)
            quantum_inputs = tf.nn.relu(tf.matmul(x_batch, v_fe_q_k) + v_fe_q_b)
            
            # 2. Quantum Sparsity Masking (Simulated Entanglement)
            active_params = v_q_full * binary_mask
            frozen_params = tf.stop_gradient(v_q_full * (1.0 - binary_mask))
            v_q_effective = active_params + frozen_params
            
            # Unstack for PennyLane compatibility
            v_q_list = tf.unstack(v_q_effective)
            
            # 3. Quantum Circuit Execution
            q_outputs_tuple = self.local_qnode(quantum_inputs, v_q_list) 
            q_outputs = tf.cast(tf.stack(q_outputs_tuple, axis=1), tf.float64)
            q_outputs = tf.ensure_shape(q_outputs, [None, QUANTUM_OUTPUT_DIM]) # Make sure QUANTUM_OUTPUT_DIM is 3
            
            # 4. Concatenation (Merge classical and quantum features)
            merged_features = tf.concat([classical_features, q_outputs], axis=1)
            
            # 5. Final Classification
            logits = tf.nn.softmax(tf.matmul(merged_features, v_cl_k) + v_cl_b)
            y_batch = tf.reshape(y_batch, [-1])
            
            # Standard Classification Loss
            classification_loss = loss_fn(y_batch, logits)
        
            # -----------------------------------------------------
            # 6. FEDPROX: PROXIMAL TERM CALCULATION
            # -----------------------------------------------------
            trainable_vars = [v_fe_c_k, v_fe_c_b, v_fe_q_k, v_fe_q_b, v_q_full, v_cl_k, v_cl_b]
            
            proximal_term = 0.0
            if mu > 0.0:
                # Calculate L2 distance between local trainable vars and frozen global vars
                for local_var, global_var in zip(trainable_vars, global_vars):
                    proximal_term += tf.reduce_sum(tf.square(local_var - global_var))
            
            # Total loss = CrossEntropy + (mu / 2) * ||w_local - w_global||^2
            total_loss = classification_loss + (mu / 2.0) * proximal_term
        
        # 7. Gradient Calculation using TOTAL LOSS
        grads = tape.gradient(total_loss, trainable_vars)
        
        # 8. Apply Gradients
        optimizer.apply_gradients(zip(grads, trainable_vars))
        
        return total_loss

    def fit(self, parameters, config):
        try:
            server_round = config.get("server_round", 1)
            activation_rate = config.get("activation_rate", 1.0) 
            steps_per_round = config.get("local_steps", 100) 
            # NEW: Get the FedProx proximal weight (mu) from server config, default to 0.0 (FedAvg behavior)
            mu = config.get("mu", 0.0) 

            # Unpacking all 7 variables
            w_fe_c_k, w_fe_c_b, w_fe_q_k, w_fe_q_b, w_q, w_cl_k, w_cl_b = parameters
            
            mask, selected_indices = generate_sparse_mask(
                seed=server_round, 
                total_params=QUANTUM_PARAMS, 
                activation_rate=activation_rate
            )
            
            # Constructing local trainable TensorFlow variables
            v_fe_c_k = tf.Variable(w_fe_c_k, dtype=tf.float64)
            v_fe_c_b = tf.Variable(w_fe_c_b, dtype=tf.float64)
            v_fe_q_k = tf.Variable(w_fe_q_k, dtype=tf.float64)
            v_fe_q_b = tf.Variable(w_fe_q_b, dtype=tf.float64)
            v_cl_k = tf.Variable(w_cl_k, dtype=tf.float64)
            v_cl_b = tf.Variable(w_cl_b, dtype=tf.float64)
            v_q_full = tf.Variable(w_q, dtype=tf.float64)
            
            # NEW: Store global weights as constants for FedProx penalty calculation
            global_vars = [
                tf.constant(w_fe_c_k, dtype=tf.float64),
                tf.constant(w_fe_c_b, dtype=tf.float64),
                tf.constant(w_fe_q_k, dtype=tf.float64),
                tf.constant(w_fe_q_b, dtype=tf.float64),
                tf.constant(w_q, dtype=tf.float64),
                tf.constant(w_cl_k, dtype=tf.float64),
                tf.constant(w_cl_b, dtype=tf.float64)
            ]
            
            mask_array = np.zeros(QUANTUM_PARAMS, dtype=np.float64)
            mask_array[selected_indices] = 1.0
            binary_mask = tf.constant(mask_array, dtype=tf.float64)

            # Replaced SGD with Adam for baseline testing
            optimizer = tf.keras.optimizers.Adam(learning_rate=0.001)
            
            with qml.Tracker() as tracker:
                for _ in range(steps_per_round):
                    x_batch, y_batch = next(self.train_iterator)
                    self.train_step(
                        x_batch, y_batch, 
                        v_fe_c_k, v_fe_c_b, v_fe_q_k, v_fe_q_b, 
                        v_q_full, v_cl_k, v_cl_b, 
                        binary_mask, optimizer,
                        global_vars, mu  # NEW: Pass FedProx arguments to train_step
                    )
            
            # Payload construction with the dynamically updated active quantum weights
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
            payload_kb = (total_params_sent * 8) / 1024
            print(f"[Client {self.cid}] Uplink: {payload_kb:.2f} KB | Active Rate: {activation_rate*100}% | Execs: {executions}")

            return payload_to_send, len(self.x_train), {"executions": float(executions)}

        except Exception as e:
            import traceback
            print(f"\n[CLIENT {self.cid} CRASH]")
            traceback.print_exc()
            raise e

    def evaluate(self, parameters, config):
        try:
            # Unpack 7 parameters
            w_fe_c_k, w_fe_c_b, w_fe_q_k, w_fe_q_b, w_q, w_cl_k, w_cl_b = parameters
            
            v_fe_c_k = tf.constant(w_fe_c_k, dtype=tf.float64)
            v_fe_c_b = tf.constant(w_fe_c_b, dtype=tf.float64)
            v_fe_q_k = tf.constant(w_fe_q_k, dtype=tf.float64)
            v_fe_q_b = tf.constant(w_fe_q_b, dtype=tf.float64)
            v_q = tf.constant(w_q, dtype=tf.float64)
            v_cl_k = tf.constant(w_cl_k, dtype=tf.float64)
            v_cl_b = tf.constant(w_cl_b, dtype=tf.float64)
            
            # Unstack for evaluate compatibility
            v_q_list = tf.unstack(v_q)
            
            loss_fn = tf.keras.losses.SparseCategoricalCrossentropy()
            total_loss = 0.0
            all_pred_probs, all_true_labels = [], [] 

            for x_batch, y_batch in self.test_dataset:
                # Parallel Forward Pass
                classical_features = tf.nn.relu(tf.matmul(x_batch, v_fe_c_k) + v_fe_c_b)
                quantum_inputs = tf.nn.relu(tf.matmul(x_batch, v_fe_q_k) + v_fe_q_b)
                
                # Execute QNode with unstacked parameter list
                q_outputs_tuple = self.local_qnode(quantum_inputs, v_q_list)
                q_outputs = tf.cast(tf.stack(q_outputs_tuple, axis=1), tf.float64)
                
                # Concatenate features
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
# 5. CLIENT FACTORY (Unchanged)
# ==========================================
CLIENT_DATA_CACHE = {}

def client_fn(context: Context) -> fl.client.Client:
    cid = context.node_config["partition-id"]
    client_id = int(cid)
    
    if client_id not in CLIENT_DATA_CACHE:
        partition = fds.load_partition(client_id, "train")
        partition.set_format("numpy")
        
        X_client = np.array(partition["image"]).reshape(-1, N_FEATURES).astype('float64') / 255.0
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
        
        # Initialize zero matrices for all 7 layers
        agg_fe_c_k = np.zeros_like(self.global_weights[0])
        agg_fe_c_b = np.zeros_like(self.global_weights[1])
        agg_fe_q_k = np.zeros_like(self.global_weights[2])
        agg_fe_q_b = np.zeros_like(self.global_weights[3])
        agg_q_sparse = np.zeros(len(selected_indices), dtype=np.float64) # Index 4
        agg_cl_k = np.zeros_like(self.global_weights[5])
        agg_cl_b = np.zeros_like(self.global_weights[6])

        for _, fit_res in results:
            client_arrays = fl.common.parameters_to_ndarrays(fit_res.parameters)
            weight = fit_res.num_examples / total_examples
            
            agg_fe_c_k += client_arrays[0] * weight
            agg_fe_c_b += client_arrays[1] * weight
            agg_fe_q_k += client_arrays[2] * weight
            agg_fe_q_b += client_arrays[3] * weight
            agg_q_sparse += client_arrays[4] * weight  # The sparse quantum updates
            agg_cl_k += client_arrays[5] * weight
            agg_cl_b += client_arrays[6] * weight

        # Apply aggregated results to global weights
        self.global_weights[0] = agg_fe_c_k
        self.global_weights[1] = agg_fe_c_b
        self.global_weights[2] = agg_fe_q_k
        self.global_weights[3] = agg_fe_q_b
        self.global_weights[4][selected_indices] = agg_q_sparse # Stitched directly based on shared mask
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
    
    # MENTOR FIX: We start with 1.0 (100%) activation rate to get a solid baseline > 80% accuracy!
    parser.add_argument('--activation_rate', type=float, default=1.0, help='Activation rate for sparse masking')
    # MENTOR FIX: Increased rounds and local steps for better FEMNIST convergence
    parser.add_argument('--rounds', type=int, default=30, help='Number of federated rounds')
    parser.add_argument('--local_steps', type=int, default=100, help='Fractional steps per round (tau)')

    args, _ = parser.parse_known_args()  

    NUM_CLIENTS = args.clients

    def fit_config(server_round: int): 
        return {
            "server_round": server_round,
            "activation_rate": args.activation_rate,
            "local_steps": args.local_steps,
            "mu": 0.1  # <-- NEW: Ορίζουμε το Proximal term factor (FedProx)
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
        client_resources={"num_cpus": 2.0, "num_gpus": 1.0},
        ray_init_args={
            "num_cpus": available_cpus, 
            "num_gpus": 1.0,            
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