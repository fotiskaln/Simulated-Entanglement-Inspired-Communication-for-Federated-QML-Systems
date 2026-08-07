# ==========================================
# 1. SETUP, PROTOBUF FIX & THREAD LOCKING
# ==========================================
import os
import logging
import warnings

# --- FORCE STRICT CPU-ONLY MODE ---
#os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
# ----------------------------------

# --- PROTOBUF COMPATIBILITY PATCH ---
try:
    from google.protobuf.message_factory import MessageFactory
    def get_message_class(self, descriptor):
        return self.GetMessageClass(descriptor)
    MessageFactory.GetPrototype = get_message_class
except ImportError:
    pass
# ------------------------------------

import tensorflow as tf
import gc
import multiprocessing

# Lock TensorFlow threads to prevent Access Violation during Ray actor reuse
tf.config.threading.set_inter_op_parallelism_threads(1)
tf.config.threading.set_intra_op_parallelism_threads(1)

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2' 
warnings.filterwarnings("ignore", message=".*complex128.*")

class ComplexWarningFilter(logging.Filter):
    def filter(self, record):
        return 'complex128 to an incompatible dtype float64' not in record.getMessage()

logger = tf.get_logger()
logger.setLevel(logging.ERROR)
logger.addFilter(ComplexWarningFilter())
tf.keras.backend.set_floatx('float64')

# Regular Imports
import flwr as fl
from flwr.common import Context
import numpy as np
import pennylane as qml
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from flwr_datasets import FederatedDataset

# ATTENTION: Load the classic pennylane script with parameter-shift
from src.federated.new_shared_seed import generate_sparse_mask


# ==========================================
# 2. DATA LOAD & CONSTANTS
# ==========================================
NUM_CLIENTS = 10
N_FEATURES = 784  # 28x28 pixels
NUM_CLASSES = 62  # FEMNIST has 62 classes

print("[*] Downloading/Loading FEMNIST via flwr_datasets...")
fds = FederatedDataset(dataset="flwrlabs/femnist", partitioners={"train": NUM_CLIENTS})

# Instead of build_hybrid_model, initialize the standalone layers
from src.quantum_models.qnn_pennylane import build_feature_extractor, build_classifier, qnode

temp_fe = build_feature_extractor(N_FEATURES)
temp_cl = build_classifier(NUM_CLASSES)

temp_cl.build((None, 3))

# Manual shape definition (Layer 1 W, Layer 1 b, Quantum W, Layer 2 W, Layer 2 b)
MODEL_SHAPES = [
    temp_fe.layers[0].kernel.shape,
    temp_fe.layers[0].bias.shape,
    (32,), # Quantum Parameters (32)
    temp_cl.layers[0].kernel.shape,
    temp_cl.layers[0].bias.shape
]

# Initialize dummy weights (Only for Server setup)
dummy_weights = [
    temp_fe.layers[0].kernel.numpy().flatten(),
    temp_fe.layers[0].bias.numpy().flatten(),
    np.random.uniform(0, 2*np.pi, 32).flatten(),
    temp_cl.layers[0].kernel.numpy().flatten(),
    temp_cl.layers[0].bias.numpy().flatten()
]

TOTAL_PARAMS = sum(np.prod(s) for s in MODEL_SHAPES)
print(f"[*] Server detected {TOTAL_PARAMS} total parameters in the decoupled hybrid model.")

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
# 4. FLOWER CLIENT (Decoupled & Stateless)
# ==========================================
class FlowerClient(fl.client.NumPyClient):
    def __init__(self, cid, x_train, y_train, x_test, y_test):
        self.cid = cid
        self.x_train = x_train
        self.y_train = y_train
        self.x_test = x_test
        self.y_test = y_test
        
        # Initialize current parameters based on globals (flat array)
        self.current_weights = np.concatenate(dummy_weights)

    def get_parameters(self, config):
        return [self.current_weights]

    def fit(self, parameters, config):
        # The Server sends the parameter array
        self.current_weights = parameters[0]
        
        server_round = config.get("server_round", 1)
        activation_rate = 0.2 
        
        # 1. Generate Synchronized Mask 
        mask, selected_indices = generate_sparse_mask(
            seed=server_round, 
            total_params=TOTAL_PARAMS, 
            activation_rate=activation_rate
        )
        
        # Find the inactive indices (The 80% that freezes)
        inactive_indices = np.setdiff1d(np.arange(TOTAL_PARAMS), selected_indices)
        
        # 2. Prepare Tensors for Dynamic Stitching
        idx_active = tf.reshape(tf.constant(selected_indices, dtype=tf.int32), [-1, 1])
        idx_inactive = tf.reshape(tf.constant(inactive_indices, dtype=tf.int32), [-1, 1])
        
        # ACTIVE WEIGHTS (tf.Variable - Gradients are calculated)
        active_vars = tf.Variable(self.current_weights[selected_indices], dtype=tf.float64)
        # INACTIVE WEIGHTS (tf.constant - PennyLane ignores them!)
        frozen_consts = tf.constant(self.current_weights[inactive_indices], dtype=tf.float64)

        optimizer = tf.keras.optimizers.Adam(learning_rate=0.01)
        loss_fn = tf.keras.losses.SparseCategoricalCrossentropy()
        
        batch_size = 32
        dataset = tf.data.Dataset.from_tensor_slices((self.x_train, self.y_train)).batch(batch_size)
        
        with qml.Tracker() as tracker:
            for x_batch, y_batch in dataset:
                with tf.GradientTape() as tape:
                    # A. Dynamic Stitching on the flat array
                    full_params = tf.tensor_scatter_nd_update(
                        tf.zeros(TOTAL_PARAMS, dtype=tf.float64), idx_active, active_vars
                    )
                    full_params = tf.tensor_scatter_nd_update(
                        full_params, idx_inactive, frozen_consts
                    )
                    
                    # B. Unflatten to the original shapes (MODEL_SHAPES)
                    unflattened = []
                    curr = 0
                    for shape in MODEL_SHAPES:
                        size = tf.reduce_prod(shape)
                        unflattened.append(tf.reshape(full_params[curr:curr+size], shape))
                        curr += size
                    
                    # C. Stateless Forward Pass (Direct mathematical operations)
                    # Dense 1
                    features = tf.matmul(x_batch, unflattened[0]) + unflattened[1]
                    features = tf.nn.relu(features)
                    
                    # Quantum Layer (Using map_fn to iterate over the batch)
                    q_weights = unflattened[2]
                    
                    # EXPLICITLY stack the python list into a Tensor and declare the output signature
                    q_outputs = tf.map_fn(
                        lambda x: tf.stack(qnode(x, q_weights)), 
                        features,
                        fn_output_signature=tf.float64
                    )
                    
                    # Dense 2
                    logits = tf.matmul(q_outputs, unflattened[3]) + unflattened[4]
                    logits = tf.nn.softmax(logits)
                    
                    # D. Loss Calculation
                    loss_value = loss_fn(y_batch, logits)
                
                # 3. Request gradients STRICTLY AND ONLY for active_vars
                grads = tape.gradient(loss_value, active_vars)
                
                # 4. Apply optimizer
                optimizer.apply_gradients(zip([grads], [active_vars]))
                
        # 5. Update local storage with the newly trained active weights
        updated_active = active_vars.numpy()
        self.current_weights[selected_indices] = updated_active
        
        executions = tracker.totals.get('executions', 0)
        
        # Extract the Payload (Using the exact same network saving logic)
        compressed_payload = np.copy(updated_active)
        
        payload_bytes = len(compressed_payload) * 8
        payload_kb = payload_bytes / 1024
        print(f"[Client {self.cid} - Fit] Uplink Cost: {len(compressed_payload)} params | {payload_bytes} Bytes ({payload_kb:.2f} KB) | Executions: {executions}")

        return [compressed_payload], len(self.x_train), {"executions": float(executions)}

    def evaluate(self, parameters, config):
        # Evaluation must also be stateless, as self.model does not exist
        self.current_weights = parameters[0]
        
        unflattened = []
        curr = 0
        for shape in MODEL_SHAPES:
            size = np.prod(shape)
            unflattened.append(self.current_weights[curr:curr+size].reshape(shape))
            curr += size
            
        loss_fn = tf.keras.losses.SparseCategoricalCrossentropy()
        
        # Forward pass on the entire Test Set (Without GradientTape)
        features = tf.matmul(self.x_test, tf.constant(unflattened[0], dtype=tf.float64)) + tf.constant(unflattened[1], dtype=tf.float64)
        features = tf.nn.relu(features)
        
        q_weights = tf.constant(unflattened[2], dtype=tf.float64)
        q_outputs = tf.map_fn(
            lambda x: tf.stack(qnode(x, q_weights)), 
            features,
            fn_output_signature=tf.float64
        )
        
        logits = tf.matmul(q_outputs, tf.constant(unflattened[3], dtype=tf.float64)) + tf.constant(unflattened[4], dtype=tf.float64)
        y_pred_probs = tf.nn.softmax(logits).numpy()
        
        loss = loss_fn(self.y_test, y_pred_probs).numpy()
        y_pred = np.argmax(y_pred_probs, axis=1)
        
        # (The previous F1, Precision, Recall, AUC calculations remain intact here)
        accuracy = np.mean(y_pred == self.y_test)
        
        try:
            auc_score = roc_auc_score(self.y_test, y_pred_probs, multi_class='ovr')
        except ValueError:
            auc_score = np.nan 

        f1 = float(f1_score(self.y_test, y_pred, average='macro', zero_division=0))
        precision = float(precision_score(self.y_test, y_pred, average='macro', zero_division=0))
        recall = float(recall_score(self.y_test, y_pred, average='macro', zero_division=0))
        
        metrics_dict = {
            "accuracy": float(accuracy),
            "f1_score": f1,
            "precision": precision,
            "recall": recall,
            "auc": float(auc_score),
            "executions": 0.0 # Do not track executions during eval
        }

        return float(loss), len(self.x_test), metrics_dict

# ==========================================
# 5. CLIENT FACTORY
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
        
        # ---------------------------------------------------------
        # ADDITION FOR DEBUGGING & HARDWARE LIMITATIONS
        # ---------------------------------------------------------
        #DEBUG_LIMIT = 32  # Set to 32 (exactly 1 batch) or 64 images
        #X_train, y_train = X_train[:DEBUG_LIMIT], y_train[:DEBUG_LIMIT]
        #X_test, y_test = X_test[:DEBUG_LIMIT], y_test[:DEBUG_LIMIT]
        # ---------------------------------------------------------

        CLIENT_DATA_CACHE[client_id] = (X_train, y_train, X_test, y_test)
    else:
        X_train, y_train, X_test, y_test = CLIENT_DATA_CACHE[client_id]
    
    return FlowerClient(cid, X_train, y_train, X_test, y_test).to_client()

# ==========================================
# 6. SERVER STRATEGY
# ==========================================
class SeedSynchronizedStrategy(fl.server.strategy.FedAvg):
    def __init__(self, total_params, model_shapes, activation_rate=0.2, **kwargs):
        super().__init__(**kwargs)
        self.total_params = total_params
        self.model_shapes = model_shapes
        self.activation_rate = activation_rate
        
        flat_initial = np.concatenate([w.flatten() for w in dummy_weights])
        self.global_weights = flat_initial

    def initialize_parameters(self, client_manager):
        # OPTIMIZED: Send the single flat array directly to the clients
        return fl.common.ndarrays_to_parameters([self.global_weights])

    def configure_fit(self, server_round, parameters, client_manager):
        config = {"server_round": server_round}
        fit_ins = fl.common.FitIns(parameters, config)
        
        clients = client_manager.sample(
            num_clients=int(NUM_CLIENTS * self.fraction_fit), 
            min_num_clients=self.min_fit_clients
        )
        return [(client, fit_ins) for client in clients]

    def aggregate_fit(self, server_round, results, failures):
        if not results:
            return None, {}

        mask, selected_indices = generate_sparse_mask(
            seed=server_round, 
            total_params=self.total_params, 
            activation_rate=self.activation_rate
        )

        total_examples = sum([fit_res.num_examples for _, fit_res in results])
        
        aggregated_sparse_payload = np.zeros(len(selected_indices), dtype=np.float64)
        for _, fit_res in results:
            # Client sends back [compressed_payload], so we grab index 0
            compressed_payload = fl.common.parameters_to_ndarrays(fit_res.parameters)[0]
            weight = fit_res.num_examples / total_examples
            aggregated_sparse_payload += compressed_payload * weight

        # Update the global flat array directly
        self.global_weights[selected_indices] = aggregated_sparse_payload
        
        # OPTIMIZED: Return the updated flat array, bypassing the unflattening overhead
        return fl.common.ndarrays_to_parameters([self.global_weights]), {}

# ==========================================
# 7. START SIMULATION
# ==========================================
if __name__ == "__main__":
    max_cores = multiprocessing.cpu_count()
    
    strategy = SeedSynchronizedStrategy(
        total_params=TOTAL_PARAMS,
        model_shapes=MODEL_SHAPES,
        activation_rate=0.2,
        fraction_fit=0.5,
        fraction_evaluate=0.5,
        min_fit_clients=2,
        min_evaluate_clients=2,
        min_available_clients=NUM_CLIENTS,
        evaluate_metrics_aggregation_fn=aggregate_metrics 
    )
    
    print(f"[*] Starting Flower Simulation with {NUM_CLIENTS} clients using {max_cores} CPU Cores...")
    
    fl.simulation.start_simulation(
        client_fn=client_fn,
        num_clients=NUM_CLIENTS,
        config=fl.server.ServerConfig(num_rounds=5),
        strategy=strategy,
        client_resources={"num_cpus": max_cores, "num_gpus": 1.0},
        ray_init_args={"num_cpus": max_cores}
    )