import os
import json
import re
import matplotlib.pyplot as plt

# ==========================================
# 1. Dynamic Paths
# ==========================================
# Repository root
BASE_DIR = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd()

# Define the results and plots directories
RESULTS_DIR = os.path.join(BASE_DIR, "qintern2026_results")
PLOTS_DIR = os.path.join(BASE_DIR, "qintern2026_plots")

def load_and_parse_results(directory):
    if not os.path.exists(directory):
        print(f"[!] The directory {directory} does not exist. Run the simulation first!")
        return {}

    parsed_data = {}

    # Iterate over all experiment subdirectories
    for folder_name in os.listdir(directory):
        folder_path = os.path.join(directory, folder_name)
        if not os.path.isdir(folder_path):
            continue
            
        history_path = os.path.join(folder_path, "history.json")
        config_path = os.path.join(folder_path, "config.json")
        
        if not os.path.exists(history_path):
            continue
            
        try:
            # 1. Extract number of clients from config.json (most robust way)
            clients = None
            if os.path.exists(config_path):
                with open(config_path, 'r') as fc:
                    config_data = json.load(fc)
                    clients = config_data.get("clients")
            
            # Fallback: extract from folder name if config is missing
            if clients is None:
                match = re.search(r"c(\d+)_", folder_name)
                clients = int(match.group(1)) if match else 10
                    
            # 2. Load the history JSON
            with open(history_path, 'r') as fh:
                history_data = json.load(fh)
                
            rate = history_data.get("activation_rate", 1.0)
            
            # 3. Extract Training Loss (fit)
            fit_data = history_data.get("fit", {})
            # Sort the string keys as integers (e.g., "1", "2", "3")
            rounds_loss = sorted([int(k) for k in fit_data.keys()])
            loss_values = [fit_data[str(r)]["train_loss"] for r in rounds_loss]
            
            # 4. Extract Evaluation Accuracy (eval)
            eval_data = history_data.get("eval", {})
            # Sort the string keys as integers (handles --eval_every logic perfectly)
            rounds_acc = sorted([int(k) for k in eval_data.keys()])
            acc_values = [eval_data[str(r)]["accuracy"] for r in rounds_acc]
            
            # Store in nested dictionary
            if clients not in parsed_data:
                parsed_data[clients] = {}
                
            parsed_data[clients][rate] = {
                "rounds_loss": rounds_loss,
                "loss_values": loss_values,
                "rounds_acc": rounds_acc,
                "acc_values": acc_values
            }
            print(f"[*] Loaded data for {clients} clients | Rate: {rate} | Dir: {folder_name}")
            
        except Exception as e:
            print(f"[!] Error reading data from {folder_name}: {e}")
                
    return parsed_data

# ==========================================
# 2. Plotting and Saving
# ==========================================
def plot_metrics_per_client_group(parsed_data):
    if not parsed_data:
        print("[!] No valid data found to plot.")
        return

    # Create plots directory if it doesn't exist
    os.makedirs(PLOTS_DIR, exist_ok=True)
    colors = ['#d62728', '#ff7f0e', '#2ca02c', '#1f77b4', '#9467bd']
    
    for clients in sorted(parsed_data.keys()):
        rates_dict = parsed_data[clients]
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        fig.suptitle(f'Federated QML - Simulated Entanglement ({clients} Clients)', fontsize=16, fontweight='bold')
        
        # Sort rates descending (e.g., 1.0, 0.5, 0.25)
        sorted_rates = sorted(rates_dict.keys(), reverse=True)
        
        for idx, rate in enumerate(sorted_rates):
            data = rates_dict[rate]
            color = colors[idx % len(colors)]
            label = f'Rate: {rate}' if rate < 1.0 else 'Baseline (Rate: 1.0)'
            
            # Plot Loss
            if data["rounds_loss"]:
                ax1.plot(data["rounds_loss"], data["loss_values"], marker='o', color=color, label=label, linewidth=2)
                
            # Plot Accuracy
            if data["rounds_acc"]:
                ax2.plot(data["rounds_acc"], data["acc_values"], marker='s', color=color, label=label, linewidth=2)

        # Formatting Loss Subplot
        ax1.set_title('Global Model Train Loss over Rounds', fontsize=14)
        ax1.set_xlabel('Communication Round', fontsize=12)
        ax1.set_ylabel('Sparse Categorical Crossentropy', fontsize=12)
        ax1.grid(True, linestyle='--', alpha=0.7)
        if sorted_rates:
            ax1.legend(title="Activation Rate")
        
        # Formatting Accuracy Subplot
        ax2.set_title('Global Model Eval Accuracy over Rounds', fontsize=14)
        ax2.set_xlabel('Communication Round', fontsize=12)
        ax2.set_ylabel('Accuracy', fontsize=12)
        ax2.grid(True, linestyle='--', alpha=0.7)
        if sorted_rates:
            ax2.legend(title="Activation Rate")
        
        plt.tight_layout()
        
        # Save in qintern2026_plots
        save_path = os.path.join(PLOTS_DIR, f'plot_{clients}_clients.png')
        plt.savefig(save_path, dpi=300)
        print(f"[*] The plot was saved successfully to: {save_path}")
        
        plt.show()

if __name__ == "__main__":
    print(f"[*] Starting data analysis from directory: {RESULTS_DIR}")
    data = load_and_parse_results(RESULTS_DIR)
    plot_metrics_per_client_group(data)