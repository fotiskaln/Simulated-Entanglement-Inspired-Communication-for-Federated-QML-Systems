# ==========================================
# 1. SETUP, PROTOBUF FIX & THREAD LOCKING
# ==========================================
import os
import logging
import warnings

# Αποκλειστική χρήση CPU (Ιδανικό για απλό Colab)
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2' 

try:
    from google.protobuf.message_factory import MessageFactory
    def get_message_class(self, descriptor):
        return self.GetMessageClass(descriptor)
    MessageFactory.GetPrototype = get_message_class
except ImportError:
    pass

import tensorflow as tf
import multiprocessing
import numpy as np

# Αποτροπή thread contention στους 2 πυρήνες του Colab
tf.config.threading.set_inter_op_parallelism_threads(1)
tf.config.threading.set_intra_op_parallelism_threads(1)

warnings.filterwarnings("ignore", message=".*complex128.*")

class ComplexWarningFilter(logging.Filter):
    def filter(self, record):
        return 'complex128 to an incompatible dtype float64' not in record.getMessage()

logger = tf.get_logger()
logger.setLevel(logging.ERROR)
logger.addFilter(ComplexWarningFilter())

# Ενεργοποίηση αυστηρού float64 για συμβατότητα με PennyLane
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

temp_fe = build_feature_extractor(N_FEATURES)
temp_cl = build_classifier(NUM_CLASSES)
temp_cl.build((None, 3))

# Αρχικοποίηση Global Βαρών (Server)
dummy_weights = [
    temp_fe.layers[0].kernel.numpy().astype(np.float64),          
    temp_fe.layers[0].bias.numpy().astype(np.float64),            
    np.random.uniform(0, 2*np.pi, QUANTUM_PARAMS).astype(np.float64),         
    temp_cl.layers[0].kernel.numpy().astype(np.float64),          
    temp_cl.layers[0].bias.numpy().astype(np.float64)             
] 

print(f"[*] Server initialized with Decoupled Hybrid Model. Quantum Params: {QUANTUM_PARAMS}")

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
# 4. FLOWER CLIENT (Static Graph Optimized)
# ==========================================
class FlowerClient(fl.client.NumPyClient):
    def __init__(self, cid, x_train, y_train, x_test, y_test):
        self.cid = cid
        self.x_train = x_train
        self.y_train = y_train
        self.x_test = x_test
        self.y_test = y_test
        self.current_weights = [np.copy(w) for w in dummy_weights]

    def get_parameters(self, config):
        return self.current_weights

    # ΟTF Compiler δημιουργεί ένα σταθερό, blazing-fast C++ γράφημα
    @tf.function
    def train_step(self, x_batch, y_batch, v_fe_k, v_fe_b, v_q_full, v_cl_k, v_cl_b, binary_mask, optimizer, local_qnode):
        loss_fn = tf.keras.losses.SparseCategoricalCrossentropy()
        
        with tf.GradientTape() as tape:
            # 1. Forward Pass
            features = tf.matmul(x_batch, v_fe_k) + v_fe_b
            features = tf.nn.relu(features)
            
            # Το v_q_full έχει σταθερό μέγεθος (32,) - Το JIT JIT Compile χτυπάει "διάνα"
            q_outputs_raw = local_qnode(features, v_q_full) 
            q_outputs = tf.transpose(tf.stack(q_outputs_raw))
            q_outputs = tf.cast(q_outputs, tf.float64)
            q_outputs = tf.ensure_shape(q_outputs, [None, 3])
            
            logits = tf.matmul(q_outputs, v_cl_k) + v_cl_b
            logits = tf.nn.softmax(logits)
            
            y_batch = tf.reshape(y_batch, [-1])
            loss_value = loss_fn(y_batch, logits)
        
        # 2. Υπολογισμός όλων των Gradients
        trainable_vars = [v_fe_k, v_fe_b, v_q_full, v_cl_k, v_cl_b]
        grads = tape.gradient(loss_value, trainable_vars)
        
        # 3. GRADIENT MASKING: Μηδενισμός κλίσεων στις ανενεργές παραμέτρους
        masked_q_grad = grads[2] * binary_mask
        grads[2] = masked_q_grad
        
        # 4. Εφαρμογή βαρών (Οι ανενεργές διατηρούν την τιμή τους αφού το step είναι 0)
        optimizer.apply_gradients(zip(grads, trainable_vars))
        
        return loss_value

    def fit(self, parameters, config):
        try:
            server_round = config.get("server_round", 1)
            activation_rate = 0.2 
            
            w_fe_k, w_fe_b, w_q, w_cl_k, w_cl_b = parameters
            
            # Shared Seed Logic
            mask, selected_indices = generate_sparse_mask(
                seed=server_round, 
                total_params=QUANTUM_PARAMS, 
                activation_rate=activation_rate
            )
            
            # Δημιουργία σταθερών TF Variables
            v_fe_k = tf.Variable(w_fe_k, dtype=tf.float64)
            v_fe_b = tf.Variable(w_fe_b, dtype=tf.float64)
            v_cl_k = tf.Variable(w_cl_k, dtype=tf.float64)
            v_cl_b = tf.Variable(w_cl_b, dtype=tf.float64)
            
            # To πλήρες κβαντικό διάνυσμα ως tf.Variable
            v_q_full = tf.Variable(w_q, dtype=tf.float64)
            
            # Κατασκευή της δυαδικής μάσκας ως Tensor
            mask_array = np.zeros(QUANTUM_PARAMS, dtype=np.float64)
            mask_array[selected_indices] = 1.0
            binary_mask = tf.constant(mask_array, dtype=tf.float64)

            optimizer = tf.keras.optimizers.Adam(learning_rate=0.01)
            local_qnode = create_qnode()
            
            batch_size = 32
            dataset = tf.data.Dataset.from_tensor_slices((self.x_train, self.y_train)).batch(batch_size).prefetch(tf.data.AUTOTUNE)
            
            with qml.Tracker() as tracker:
                for x_batch, y_batch in dataset:
                    self.train_step(x_batch, y_batch, v_fe_k, v_fe_b, v_q_full, v_cl_k, v_cl_b, binary_mask, optimizer, local_qnode)
            
            # Εξαγωγή ΜΟΝΟ των ενεργών βαρών για αποστολή (Διατήρηση χαμηλού communication cost)
            updated_full_q = v_q_full.numpy()
            updated_active_q = updated_full_q[selected_indices]
            
            payload_to_send = [
                v_fe_k.numpy(),
                v_fe_b.numpy(),
                updated_active_q, # Αποστολή π.χ. 6 παραμέτρων αντί για 32
                v_cl_k.numpy(),
                v_cl_b.numpy()
            ]
            
            # Αποθήκευση τοπικά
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
            print(f"\n[CLIENT {self.cid} CRASH] Προέκυψε κρίσιμο σφάλμα στο fit:")
            traceback.print_exc()
            raise e

    def evaluate(self, parameters, config):
        # ... Ο κώδικας evaluate παραμένει ακριβώς όπως τον είχες στην Εκδοχή 1 ...
        try:
            w_fe_k, w_fe_b, w_q, w_cl_k, w_cl_b = parameters
            
            v_fe_k = tf.constant(w_fe_k, dtype=tf.float64)
            v_fe_b = tf.constant(w_fe_b, dtype=tf.float64)
            v_q = tf.constant(w_q, dtype=tf.float64)
            v_cl_k = tf.constant(w_cl_k, dtype=tf.float64)
            v_cl_b = tf.constant(w_cl_b, dtype=tf.float64)
            
            loss_fn = tf.keras.losses.SparseCategoricalCrossentropy()
            batch_size = 64
            dataset = tf.data.Dataset.from_tensor_slices((self.x_test, self.y_test)).batch(batch_size).prefetch(tf.data.AUTOTUNE)
            
            total_loss = 0.0
            all_pred_probs = []

            local_qnode = create_qnode()  
            for x_batch, y_batch in dataset:
                features = tf.nn.relu(tf.matmul(x_batch, v_fe_k) + v_fe_b)
                
                q_outputs_raw = local_qnode(features, v_q)
                q_outputs = tf.cast(tf.transpose(tf.stack(q_outputs_raw)), tf.float64)
                
                logits = tf.matmul(q_outputs, v_cl_k) + v_cl_b
                probs = tf.nn.softmax(logits)
                
                batch_loss = loss_fn(y_batch, probs)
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
            print(f"\n[CLIENT {self.cid} CRASH] Προέκυψε κρίσιμο σφάλμα στο evaluate:")
            traceback.print_exc()
            raise e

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

        CLIENT_DATA_CACHE[client_id] = (X_train, y_train, X_test, y_test)
    else:
        X_train, y_train, X_test, y_test = CLIENT_DATA_CACHE[client_id]
    
    return FlowerClient(cid, X_train, y_train, X_test, y_test).to_client()

# ==========================================
# 6. SERVER STRATEGY
# ==========================================
class SeedSynchronizedStrategy(fl.server.strategy.FedAvg):
    def __init__(self, activation_rate=0.2, **kwargs):
        super().__init__(**kwargs)
        self.activation_rate = activation_rate
        self.QUANTUM_PARAMS = 32
        
        self.global_weights = [np.copy(w) for w in dummy_weights]

    def initialize_parameters(self, client_manager):
        return fl.common.ndarrays_to_parameters(self.global_weights)

    def aggregate_fit(self, server_round, results, failures):
        if not results:
            return None, {}

        # Ο Server αναδημιουργεί τη μάσκα για να ξέρει πού να βάλει τα sparse updates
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
        # Ο Server επανασυνθέτει το Global State βάζοντας τα received sparse weights στις σωστές θέσεις
        self.global_weights[2][selected_indices] = agg_q_sparse 
        self.global_weights[3] = agg_cl_k
        self.global_weights[4] = agg_cl_b
        
        return fl.common.ndarrays_to_parameters(self.global_weights), {}

# ==========================================
# 7. START SIMULATION (Colab CPU Profile)
# ==========================================
if __name__ == "__main__":
    # Στο δωρεάν Colab, έχουμε πρακτικά 2 vCPUs
    strategy = SeedSynchronizedStrategy(
        activation_rate=0.2,
        fraction_fit=0.5,
        fraction_evaluate=0.5,
        min_fit_clients=2,
        min_evaluate_clients=2,
        min_available_clients=NUM_CLIENTS,
        evaluate_metrics_aggregation_fn=aggregate_metrics 
    )
    
    print(f"[*] Starting Flower Simulation specifically optimized for Google Colab CPU...")
    
    fl.simulation.start_simulation(
        client_fn=client_fn,
        num_clients=NUM_CLIENTS,
        config=fl.server.ServerConfig(num_rounds=5),
        strategy=strategy,
        # Αναθέτουμε 1 CPU ανά Client. Με max 2 διαθέσιμους πυρήνες, το Ray θα τρέχει 2 clients ταυτόχρονα.
        client_resources={"num_cpus": 1.0, "num_gpus": 0.0},
        ray_init_args={
            "num_cpus": 2, 
            "num_gpus": 0.0, 
            "_node_ip_address": "127.0.0.1"
        }
    )