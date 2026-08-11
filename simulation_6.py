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
# 4. FLOWER CLIENT 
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

        # ==========================================
        # PERSISTENT DATA PIPELINES (RAM CACHED)
        # ==========================================
        # Training Pipeline
        train_batch_size = 32
        self.train_dataset = tf.data.Dataset.from_tensor_slices((self.x_train, self.y_train))
        self.train_dataset = self.train_dataset.cache() 
        self.train_dataset = self.train_dataset.shuffle(buffer_size=len(self.x_train))
        self.train_dataset = self.train_dataset.batch(train_batch_size, drop_remainder=True).repeat().prefetch(tf.data.AUTOTUNE)
        self.train_iterator = iter(self.train_dataset)

        # Evaluation Pipeline
        eval_batch_size = 64
        self.test_dataset = tf.data.Dataset.from_tensor_slices((self.x_test, self.y_test))
        self.test_dataset = self.test_dataset.cache()
        self.test_dataset = self.test_dataset.batch(eval_batch_size, drop_remainder=True).prefetch(tf.data.AUTOTUNE)

    def get_parameters(self, config):
        """
        Returns the current local model weights.
        """
        return self.current_weights

    # Disables AutoGraph to prevent TensorFlow from mangling PennyLane's internal Python abstractions.
    @tf.function(autograph=False)
    def train_step(self, x_batch, y_batch, v_fe_k, v_fe_b, v_q_full, v_cl_k, v_cl_b, binary_mask, optimizer):
        """
        Εκτελεί ένα compiled forward/backward pass.
        Διασπά τον quantum tensor σε scalars (tf.unstack) για να επιτρέψει στο PennyLane
        να αγνοήσει φυσικά (hardware level) τα parameter-shifts για τις παγωμένες παραμέτρους.
        """
        loss_fn = tf.keras.losses.SparseCategoricalCrossentropy()
        
        with tf.GradientTape() as tape:
            # 1. Κλασικό Feature Extraction (Εξαγωγή Χαρακτηριστικών)
            features = tf.nn.relu(tf.matmul(x_batch, v_fe_k) + v_fe_b)
            
            # 2. Διαχωρισμός Ενεργών και Μη-Ενεργών Κβαντικών Παραμέτρων
            active_params = v_q_full * binary_mask
            frozen_params = tf.stop_gradient(v_q_full * (1.0 - binary_mask))
            
            # 3. Ανασύνθεση του tensor (Shape: [32])
            v_q_effective = active_params + frozen_params
            
            # 4. Η ΚΡΙΣΙΜΗ ΑΛΛΑΓΗ: Αποσύνθεση του tensor σε λίστα από 32 βαθμωτούς (scalars)
            v_q_list = tf.unstack(v_q_effective)
            
            # 5. Κβαντικό Επίπεδο: Περνάμε τη λίστα αντί για τον ενιαίο tensor
            q_outputs_tuple = self.local_qnode(features, v_q_list)
            
            # 6. Μορφοποίηση εξόδου κβαντικού κυκλώματος
            q_outputs = tf.cast(tf.stack(q_outputs_tuple, axis=1), tf.float64)
            q_outputs = tf.ensure_shape(q_outputs, [None, 3])
            
            # 7. Κλασική Ταξινόμηση (Classification) και υπολογισμός Loss
            logits = tf.nn.softmax(tf.matmul(q_outputs, v_cl_k) + v_cl_b)
            y_batch = tf.reshape(y_batch, [-1])
            loss_value = loss_fn(y_batch, logits)
            
        # 8. Υπολογισμός και Εφαρμογή Κλίσεων (Το v_q_full παραμένει ο στόχος του optimizer)
        trainable_vars = [v_fe_k, v_fe_b, v_q_full, v_cl_k, v_cl_b]
        grads = tape.gradient(loss_value, trainable_vars)
        optimizer.apply_gradients(zip(grads, trainable_vars))
        
        return loss_value

    def fit(self, parameters, config):
        """
        Initiates the local training cycle utilizing shared-seed entanglement simulation for parameter sparsity.
        """
        try:
            server_round = config.get("server_round", 1)
            activation_rate = config.get("activation_rate", 0.2) 
            steps_per_round = config.get("local_steps", 50) # Δυναμική λήψη fractional steps
            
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

            optimizer = tf.keras.optimizers.SGD(learning_rate=0.05)
            
            # Iterates through the persistent local dataset via the iterator
            with qml.Tracker() as tracker:
                for _ in range(steps_per_round):
                    x_batch, y_batch = next(self.train_iterator)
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
        Evaluates the global model parameters against the local test dataset.
        """
        try:
            w_fe_k, w_fe_b, w_q, w_cl_k, w_cl_b = parameters
            
            # Utilizes constants for inference to bypass TensorFlow GradientTape overhead.
            v_fe_k = tf.constant(w_fe_k, dtype=tf.float64)
            v_fe_b = tf.constant(w_fe_b, dtype=tf.float64)
            v_q = tf.constant(w_q, dtype=tf.float64)
            v_cl_k = tf.constant(w_cl_k, dtype=tf.float64)
            v_cl_b = tf.constant(w_cl_b, dtype=tf.float64)
            
            loss_fn = tf.keras.losses.SparseCategoricalCrossentropy()
            
            total_loss = 0.0
            all_pred_probs = []
            all_true_labels = [] 

            # Χρήση του Persistent Evaluation Pipeline
            for x_batch, y_batch in self.test_dataset:
                features = tf.nn.relu(tf.matmul(x_batch, v_fe_k) + v_fe_b)

                v_q_list = tf.unstack(v_q)
                
                # Executes the quantum circuit using implicitly batched inputs and unbatched parameters.
                q_outputs_tuple = self.local_qnode(features, v_q_list)
                q_outputs = tf.cast(tf.stack(q_outputs_tuple, axis=1), tf.float64)
                
                logits = tf.matmul(q_outputs, v_cl_k) + v_cl_b
                probs = tf.nn.softmax(logits)
                
                batch_loss = loss_fn(y_batch, probs)
                total_loss += batch_loss.numpy() * len(x_batch)
                
                all_pred_probs.extend(probs.numpy())
                all_true_labels.extend(y_batch.numpy()) 
                
            # Μετατροπή σε Numpy Arrays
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



import argparse
import multiprocessing
import os
import json
from datetime import datetime

class NumpyEncoder(json.JSONEncoder):
    """ Custom encoder for numpy data types """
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
# 7. START SIMULATION (Optimized for GPU & Colab)
# ==========================================
if __name__ == "__main__":
    # 1. Setup Argparse για εύκολη εκτέλεση διαφορετικών πειραμάτων
    parser = argparse.ArgumentParser(description='Simulated Entanglement FQML')
    parser.add_argument('--clients', type=int, default=10, help='Total number of clients')
    parser.add_argument('--activation_rate', type=float, default=0.2, help='Activation rate for sparse masking')
    parser.add_argument('--rounds', type=int, default=5, help='Number of federated rounds')
    parser.add_argument('--local_steps', type=int, default=50, help='Fractional steps per round (tau)')

    args, _ = parser.parse_known_args()  

    NUM_CLIENTS = args.clients

    def fit_config(server_round: int): 
        return {
            "server_round": server_round,
            "activation_rate": args.activation_rate,
            "local_steps": args.local_steps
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
    
    # 2. Αφήνουμε το σύστημα να δει πόσα CPU cores έχει το Colab Pro πραγματικά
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
# 8. ΑΥΤΟΜΑΤΗ ΑΠΟΘΗΚΕΥΣΗ ΣΤΟ REPOSITORY
# ==========================================
    # Εντοπίζει δυναμικά τον φάκελο από τον οποίο τρέχει το script (το root του repo)
    BASE_DIR = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd()
    
    # Δημιουργεί τον φάκελο qintern2026_results μέσα στο repo
    results_dir = os.path.join(BASE_DIR, "qintern2026_results")
    os.makedirs(results_dir, exist_ok=True)
    
    # Φτιάχνουμε το όνομα του αρχείου
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"results_clients_{NUM_CLIENTS}_rate_{args.activation_rate}_{timestamp}.json"
    filepath = os.path.join(results_dir, filename)
    
    # 4. Εξάγουμε τα δεδομένα
    results_dict = {
        "losses_distributed": history.losses_distributed,
        "metrics_distributed": history.metrics_distributed,
        "metrics_centralized": history.metrics_centralized
    }
    
    # 5. Γράφουμε το αρχείο
    with open(filepath, 'w') as f:
        json.dump(results_dict, f, indent=4, cls=NumpyEncoder)
        
    print(f"\n[*] SUCCESS: Τα αποτελέσματα αποθηκεύτηκαν στο: {filepath}")