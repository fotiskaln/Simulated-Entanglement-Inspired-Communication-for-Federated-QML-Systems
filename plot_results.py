import os
import json
import re
import matplotlib.pyplot as plt

# ==========================================
# 1. ΔΥΝΑΜΙΚΑ PATHS
# ==========================================
# Βρίσκουμε πού βρισκόμαστε (repository root)
BASE_DIR = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd()

# Ορίζουμε τους γειτονικούς φακέλους
RESULTS_DIR = os.path.join(BASE_DIR, "qintern2026_results")
PLOTS_DIR = os.path.join(BASE_DIR, "qintern2026_plots")

def load_and_parse_results(directory):
    if not os.path.exists(directory):
        print(f"[!] Ο φάκελος {directory} δεν βρέθηκε. Τρέξε πρώτα το simulation!")
        return {}

    parsed_data = {}
    pattern = re.compile(r"results_clients_(\d+)_rate_([\d\.]+)_")

    for filename in os.listdir(directory):
        if not filename.endswith(".json"):
            continue
            
        match = pattern.search(filename)
        if match:
            clients = int(match.group(1))
            rate = float(match.group(2))
            
            filepath = os.path.join(directory, filename)
            with open(filepath, 'r') as f:
                try:
                    data = json.load(f)
                    if clients not in parsed_data:
                        parsed_data[clients] = {}
                    parsed_data[clients][rate] = data
                    print(f"[*] Φορτώθηκε: {filename}")
                except Exception as e:
                    print(f"[!] Σφάλμα ανάγνωσης {filename}: {e}")
                    
    return parsed_data

# ==========================================
# 2. PLOTTING & ΑΠΟΘΗΚΕΥΣΗ ΣΤΟΝ ΦΑΚΕΛΟ
# ==========================================
def plot_metrics_per_client_group(parsed_data):
    if not parsed_data:
        return

    # Δημιουργούμε τον φάκελο των plots αν δεν υπάρχει ήδη
    os.makedirs(PLOTS_DIR, exist_ok=True)
    colors = ['#d62728', '#ff7f0e', '#2ca02c', '#1f77b4', '#9467bd']
    
    for clients in sorted(parsed_data.keys()):
        rates_dict = parsed_data[clients]
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        fig.suptitle(f'Federated QML - Simulated Entanglement ({clients} Clients)', fontsize=16, fontweight='bold')
        
        sorted_rates = sorted(rates_dict.keys(), reverse=True)
        
        for idx, rate in enumerate(sorted_rates):
            data = rates_dict[rate]
            color = colors[idx % len(colors)]
            label = f'Rate: {rate}' if rate < 1.0 else 'Baseline (Rate: 1.0)'
            
            losses = data.get("losses_distributed", [])
            if losses:
                rounds_loss = [x[0] for x in losses]
                loss_values = [x[1] for x in losses]
                ax1.plot(rounds_loss, loss_values, marker='o', color=color, label=label, linewidth=2)
                
            metrics = data.get("metrics_distributed", {})
            accuracy_data = metrics.get("accuracy", [])
            if accuracy_data:
                rounds_acc = [x[0] for x in accuracy_data]
                acc_values = [x[1] for x in accuracy_data]
                ax2.plot(rounds_acc, acc_values, marker='s', color=color, label=label, linewidth=2)

        ax1.set_title('Global Model Loss over Rounds', fontsize=14)
        ax1.set_xlabel('Communication Round', fontsize=12)
        ax1.set_ylabel('Sparse Categorical Crossentropy', fontsize=12)
        ax1.grid(True, linestyle='--', alpha=0.7)
        ax1.legend(title="Activation Rate")
        
        ax2.set_title('Global Model Accuracy over Rounds', fontsize=14)
        ax2.set_xlabel('Communication Round', fontsize=12)
        ax2.set_ylabel('Accuracy', fontsize=12)
        ax2.grid(True, linestyle='--', alpha=0.7)
        ax2.legend(title="Activation Rate")
        
        plt.tight_layout()
        
        # Αποθήκευση της εικόνας μέσα στο qintern2026_plots
        save_path = os.path.join(PLOTS_DIR, f'plot_{clients}_clients.png')
        plt.savefig(save_path, dpi=300)
        print(f"[*] Το γράφημα αποθηκεύτηκε επιτυχώς στο: {save_path}")
        
        plt.show()

if __name__ == "__main__":
    print(f"[*] Έναρξη ανάλυσης δεδομένων από το directory: {RESULTS_DIR}")
    data = load_and_parse_results(RESULTS_DIR)
    plot_metrics_per_client_group(data)