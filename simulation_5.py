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
from src.quantum_models.qnn_pennylane import build_feature_extractor, build_classifier, create_qnode

# ==========================================
# 2. DATA LOAD & CONSTANTS
# ==========================================
NUM_CLIENTS = 10
N_FEATURES = 784  
NUM_CLASSES = 62  
QUANTUM_PARAMS = 32

print("[*] Downloading/Loading FEMNIST via flwr_datasets...")
fds = FederatedDataset(dataset="flwrlabs/femnist", partitioners={"train": NUM_CLIENTS})

# Instantiates dummy classical layers to extract the required architectural shapes.
temp_fe = build_feature_extractor(N_FEATURES)
temp_cl = build_classifier(NUM_CLASSES)
temp_cl.build((None, 3))

# Initializes the global weights for the decoupled hybrid model on the server side.
dummy_weights = [
    temp_fe.layers[0].kernel.numpy().astype(np.float64),          
    temp_fe.layers[0].bias.numpy().astype(np.float64),            
    np.random.uniform(0, 2 * np.pi, QUANTUM_PARAMS).astype(np.float64),         
    temp_cl.layers[0].kernel.numpy().astype(np.float64),          
    temp_cl.layers[0].bias.numpy().astype(np.float64)             
] 

print(f"[*] Server initialized with Decoupled Hybrid Model. Quantum Params: {QUANTUM_PARAMS}")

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
# 4. FLOWER CLIENT (AutoGraph & Map_fn Optimized)
# ==========================================
class FlowerClient(fl.client.NumPyClient):
    """
    Implements a stateless federated client optimized for hybrid quantum-classical execution and sparse communication.
    """
    def __init__(self, cid, x_train, y_train, x_test, y_test):
        self.cid = cid
        self.x_train = x_train
        self.y_train = y_train
        self.x_test = x_test
        self.y_test = y_test
        self.current_weights = [np.copy(w) for w in dummy_weights]
        
        # Instantiates the QNode strictly once during client initialization to maintain graph stability.
        self.local_qnode = create_qnode()

    def get_parameters(self, config):
        """
        Returns the current local model weights.
        """
        return self.current_weights

    # Disables AutoGraph to prevent TensorFlow from mangling PennyLane's internal Python abstractions.
    @tf.function(autograph=False)
    def train_step(self, x_batch, y_batch, v_fe_k, v_fe_b, v_q_full, v_cl_k, v_cl_b, binary_mask, optimizer):
        """
        Executes a compiled forward and backward pass. Uses a compiled C++ map_fn to safely bypass PennyLane #4462.
        """
        loss_fn = tf.keras.losses.SparseCategoricalCrossentropy()
        
        with tf.GradientTape() as tape:
            # Executes the classical feature extraction layer.
            features = tf.nn.relu(tf.matmul(x_batch, v_fe_k) + v_fe_b)
            
            # Isolates the quantum execution per batch element via a compiled C++ while_loop (tf.map_fn).
            # This mathematically guarantees compatibility with the parameter-shift rule without breaking the static graph.
            def _qnode_caller(feat):
                res_tuple = self.local_qnode(feat, v_q_full)
                return tf.cast(tf.stack(res_tuple), tf.float64)
                
            q_outputs = tf.map_fn(
                _qnode_caller,
                features,
                fn_output_signature=tf.TensorSpec(shape=(3,), dtype=tf.float64)
            )
            q_outputs = tf.ensure_shape(q_outputs, [None, 3])
            
            # Executes the classical classification layer and calculates categorical loss.
            logits = tf.nn.softmax(tf.matmul(q_outputs, v_cl_k) + v_cl_b)
            y_batch = tf.reshape(y_batch, [-1])
            loss_value = loss_fn(y_batch, logits)
        
        # Computes the full parameter gradients utilizing the parameter-shift rule explicitly per element.
        trainable_vars = [v_fe_k, v_fe_b, v_q_full, v_cl_k, v_cl_b]
        grads = tape.gradient(loss_value, trainable_vars)
        
        # Applies gradient masking to strictly isolate training to the selected active quantum parameters.
        masked_q_grad = grads[2] * binary_mask
        grads[2] = masked_q_grad
        
        # Updates weights through the optimizer. Non-active quantum parameters remain mathematically unchanged.
        optimizer.apply_gradients(zip(grads, trainable_vars))
        
        return loss_value

    @tf.function(autograph=False)
    def eval_step(self, x_batch, y_batch, v_fe_k, v_fe_b, v_q_full, v_cl_k, v_cl_b):
        """
        Executes a compiled, static-graph forward pass for blazing-fast inference evaluation.
        """
        loss_fn = tf.keras.losses.SparseCategoricalCrossentropy()
        features = tf.nn.relu(tf.matmul(x_batch, v_fe_k) + v_fe_b)
        
        def _qnode_caller(feat):
            res_tuple = self.local_qnode(feat, v_q_full)
            return tf.cast(tf.stack(res_tuple), tf.float64)
            
        q_outputs = tf.map_fn(
            _qnode_caller,
            features,
            fn_output_signature=tf.TensorSpec(shape=(3,), dtype=tf.float64)
        )
        q_outputs = tf.ensure_shape(q_outputs, [None, 3])
        
        logits = tf.matmul(q_outputs, v_cl_k) + v_cl_b
        probs = tf.nn.softmax(logits)
        
        y_batch = tf.reshape(y_batch, [-1])
        loss_value = loss_fn(y_batch, probs)
        
        return probs, loss_value

    def fit(self, parameters, config):
        """
        Initiates the local training cycle utilizing shared-seed entanglement simulation for parameter sparsity.
        """
        try:
            server_round = config.get("server_round", 1)
            activation_rate = 0.2 
            
            w_fe_k, w_fe_b, w_q, w_cl_k, w_cl_b = parameters
            
            # Generates the synchronized sparse mask based on the current federated round.
            mask, selected_indices = generate_sparse_mask(
                seed=server_round, 
                total_params=QUANTUM_PARAMS, 
                activation_rate=activation_rate
            )
            
            # Constructs TensorFlow variables representing the hybrid neural network architecture.
            v_fe_k = tf.Variable(w_fe_k, dtype=tf.float64)
            v_fe_b = tf.Variable(w_fe_b, dtype=tf.float64)
            v_cl_k = tf.Variable(w_cl_k, dtype=tf.float64)
            v_cl_b = tf.Variable(w_cl_b, dtype=tf.float64)
            v_q_full = tf.Variable(w_q, dtype=tf.float64)
            
            # Constructs the binary boolean mask required for gradient manipulation.
            mask_array = np.zeros(QUANTUM_PARAMS, dtype=np.float64)
            mask_array[selected_indices] = 1.0
            binary_mask = tf.constant(mask_array, dtype=tf.float64)

            optimizer = tf.keras.optimizers.Adam(learning_rate=0.01)
            
            batch_size = 32
            # Enforces drop_remainder=True to guarantee static graph stability and prevent batch mismatch errors.
            dataset = tf.data.Dataset.from_tensor_slices((self.x_train, self.y_train)).batch(batch_size, drop_remainder=True).prefetch(tf.data.AUTOTUNE)
            
            # Iterates through the local dataset to train the active subset of parameters.
            with qml.Tracker() as tracker:
                for x_batch, y_batch in dataset:
                    self.train_step(x_batch, y_batch, v_fe_k, v_fe_b, v_q_full, v_cl_k, v_cl_b, binary_mask, optimizer)
            
            # Extracts the selectively updated quantum weights to construct the uplink payload.
            updated_full_q = v_q_full.numpy()
            updated_active_q = updated_full_q[selected_indices]
            
            payload_to_send = [
                v_fe_k.numpy(),
                v_fe_b.numpy(),
                updated_active_q,  
                v_cl_k.numpy(),
                v_cl_b.numpy()
            ]
            
            # Caches the full operational model state locally.
            self.current_weights = [
                payload_to_send[0], payload_to_send[1],
                updated_full_q, 
                payload_to_send[3], payload_to_send[4]
            ]

            executions = tracker.totals.get('executions', 0)
            total_params_sent = sum(w.size for w in payload_to_send)
            payload_kb = (total_params_sent * 8) / 1024
            print(f"[Client {self.cid}] Uplink: {total_params_sent} params | {payload_kb:.2f} KB | Execs: {executions}")

            return payload_to_send, len(self.x_train), {"executions": float(executions)}

        except Exception as e:
            import traceback
            print(f"\n[CLIENT {self.cid} CRASH] A critical error occurred during the fit operation:")
            traceback.print_exc()
            raise e

    def evaluate(self, parameters, config):
        """
        Evaluates the global model parameters against the local test dataset via optimized inference steps.
        """
        try:
            w_fe_k, w_fe_b, w_q, w_cl_k, w_cl_b = parameters
            
            # Utilizes constants for inference to bypass TensorFlow GradientTape overhead.
            v_fe_k = tf.constant(w_fe_k, dtype=tf.float64)
            v_fe_b = tf.constant(w_fe_b, dtype=tf.float64)
            v_q = tf.constant(w_q, dtype=tf.float64)
            v_cl_k = tf.constant(w_cl_k, dtype=tf.float64)
            v_cl_b = tf.constant(w_cl_b, dtype=tf.float64)
            
            batch_size = 64
            dataset = tf.data.Dataset.from_tensor_slices((self.x_test, self.y_test)).batch(batch_size, drop_remainder=True).prefetch(tf.data.AUTOTUNE)
            
            total_loss = 0.0
            all_pred_probs = []

            for x_batch, y_batch in dataset:
                # Dispatches computation to the blazing-fast compiled eval_step function.
                probs, batch_loss = self.eval_step(x_batch, y_batch, v_fe_k, v_fe_b, v_q, v_cl_k, v_cl_b)
                
                total_loss += batch_loss.numpy() * len(x_batch)
                all_pred_probs.extend(probs.numpy())
                
            avg_loss = total_loss / len(self.x_test)
            y_pred_probs = np.array(all_pred_probs)
            y_pred = np.argmax(y_pred_probs, axis=1)
            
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
                "executions": 0.0 
            }

            return float(avg_loss), len(self.x_test), metrics_dict
            
        except Exception as e:
            import traceback
            print(f"\n[CLIENT {self.cid} CRASH] A critical error occurred during the evaluate operation:")
            traceback.print_exc()
            raise e

# ==========================================
# 5. CLIENT FACTORY
# ==========================================
CLIENT_DATA_CACHE = {}

def client_fn(context: Context) -> fl.client.Client:
    """
    Instantiates clients dynamically using Ray, caching the dataset partitions to prevent memory exhaustion.
    """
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
    """
    Defines a custom Federated Averaging strategy that orchestrates sparse quantum weight aggregation.
    """
    def __init__(self, activation_rate=0.2, **kwargs):
        super().__init__(**kwargs)
        self.activation_rate = activation_rate
        self.QUANTUM_PARAMS = 32
        
        self.global_weights = [np.copy(w) for w in dummy_weights]

    def initialize_parameters(self, client_manager):
        """
        Dispatches the initial unified global weights to all clients prior to round 1.
        """
        return fl.common.ndarrays_to_parameters(self.global_weights)

    def aggregate_fit(self, server_round, results, failures):
        """
        Aggregates incoming client payloads and stitches the sparse quantum updates into the global state.
        """
        if not results:
            return None, {}

        # Reconstructs the synchronized mask on the server side to correctly map incoming sparse updates.
        mask, selected_indices = generate_sparse_mask(
            seed=server_round, 
            total_params=self.QUANTUM_PARAMS, 
            activation_rate=self.activation_rate
        )

        total_examples = sum([fit_res.num_examples for _, fit_res in results])
        
        agg_fe_k = np.zeros_like(self.global_weights[0])
        agg_fe_b = np.zeros_like(self.global_weights[1])
        agg_q_sparse = np.zeros(len(selected_indices), dtype=np.float64)
        agg_cl_k = np.zeros_like(self.global_weights[3])
        agg_cl_b = np.zeros_like(self.global_weights[4])

        # Performs standard weighted federated averaging on the incoming arrays.
        for _, fit_res in results:
            client_arrays = fl.common.parameters_to_ndarrays(fit_res.parameters)
            weight = fit_res.num_examples / total_examples
            
            agg_fe_k += client_arrays[0] * weight
            agg_fe_b += client_arrays[1] * weight
            agg_q_sparse += client_arrays[2] * weight 
            agg_cl_k += client_arrays[3] * weight
            agg_cl_b += client_arrays[4] * weight

        self.global_weights[0] = agg_fe_k
        self.global_weights[1] = agg_fe_b
        
        # Applies the aggregated sparse quantum weights back into their absolute topological indices.
        self.global_weights[2][selected_indices] = agg_q_sparse 
        
        self.global_weights[3] = agg_cl_k
        self.global_weights[4] = agg_cl_b
        
        return fl.common.ndarrays_to_parameters(self.global_weights), {}

# ==========================================
# 7. START SIMULATION (Optimized for GPU)
# ==========================================
if __name__ == "__main__":
    strategy = SeedSynchronizedStrategy(
        activation_rate=0.2,
        fraction_fit=0.5,
        fraction_evaluate=0.5,
        min_fit_clients=2,
        min_evaluate_clients=2,
        min_available_clients=NUM_CLIENTS,
        evaluate_metrics_aggregation_fn=aggregate_metrics 
    )
    
    print(f"[*] Starting Flower Simulation specifically optimized for parallel GPU execution...")
    
    fl.simulation.start_simulation(
        client_fn=client_fn,
        num_clients=NUM_CLIENTS,
        config=fl.server.ServerConfig(num_rounds=5),
        strategy=strategy,
        # Allocates 0.5 GPU capability per client, enforcing exactly two parallel operational clients inside Ray.
        client_resources={"num_cpus": 1.0, "num_gpus": 0.5},
        ray_init_args={
            "num_cpus": 2, 
            "num_gpus": 1.0, 
            "_node_ip_address": "127.0.0.1"
        }
    )