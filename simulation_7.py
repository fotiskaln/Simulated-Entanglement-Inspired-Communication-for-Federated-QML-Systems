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