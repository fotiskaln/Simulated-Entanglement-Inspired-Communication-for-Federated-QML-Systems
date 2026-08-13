# ⚛️ Simulated-Entanglement-Inspired-Communication-for-Federated-QML-Systems
This repository contains the source code and experimental framework for our researched project developed during the Qintern2026 program and is planned to continue being worked on for eventual publication. It implements a hybrid Quantum-Classical Federated Learning enviroment (FQML), utilizing a simulated entaglement-ispired communication layer using shared seeds to reduce both classical communication overhead and theoretical quantum computational cost.

## 👥 Team
* Members: Christodoulopoulos Michail, Kallonis Fotios  
* Mentors: Ioannis Theodonis, Nouhaila Innan

## 🎯 Abstract & Motivation
Federated Quantum Machine Learning systems are challenged when it comes to communication overhead and execution costs on Quantum Processing Units (QPUs).Standard gradient calculation models on physical hardware via the parameter-shift rule requires $2N$ circuit evaluations for $N$ parameters. 
This project introduces the Seed-Synchronized Sparse Quantum Federated Learning algorithm. By establishing a shared random seed across the federated network, both the server and clients independently generate identical binary masks (simulated entanglement). This synchronization allows clients to perform selective (sparse) quantum training, freezing specific parameterized quantum gates and transmitting only the updated weights back to the server.

### Key Contributions
* Communication Efficiency: Clients transmit only a fraction ($K < N$) of the quantum parameters per round, significantly reducing uplink payload. 
* Quantum Computational Sparsity: Theoretically reduces the local quantum evaluations from $O(N)$ to $O(K)$ by targeting only the active parameters designated by the shared mask.
* Decoupled Architecture: Utilizes an optimized hybrid model, combining classical feature extraction and classification layers with a PennyLane-based Parameterized Quantum Circuit (PQC). 

## 🏗️ Algorithm Execution FlowServer Broadcast:
1. The server broadcasts the global model weights and the current communication round $t$ (which acts as the shared seed).
2. Synchronized Mask Generation: All nodes use the seed $t$ to initialize a PRNG, generating a binary mask with exactly $K$ active indices based on the defined activation_rate.
3. Sparse Quantum Training: Clients locally train the model. Unselected parameters are frozen, ensuring that only active parameters are updated.
4. Payload Compression: Clients extract and transmit only $K$ updated parameter values.
5. Decompression & Aggregation: The server reconstructs the sparse updates using the identical mask and aggregates them via standard FedAvg.

## ⚙️ Installation & Requirements
The project is configured to run smoothly in a WSL (Windows Subsystem for Linux) environment or Google Colab. 
Ensure you have Python 3.11+ installed. Create a virtual environment and install the dependencies:
```
python3 -m venv qml_env
source qml_env/bin/activate
pip install -r requirements.txt
```
*Core Dependencies:* TensorFlow, PennyLane, PennyLane-Lightning-GPU, Flower (flwr), and flwr_datasets.  

## 🚀 Running the Simulation
To execute an FQML simulation using the optimized setup, run the main simulation script. You can adjust the number of clients, activation rate, and local steps via CLI arguments.
```
python simulation_5.py --clients 20 --activation_rate 0.2 --rounds 50 --local_steps 50
```

### Arguments:
* --clients: Total number of federated clients (default: 10).
* --activation_rate: The fraction of active quantum parameters per round (e.g., 0.2 for 20% active).
* --rounds: Total number of federated communication rounds.
* --local_steps: Fractional steps per round.

Results (Loss, Accuracy, and Execution Metrics) are automatically saved as JSON files in the qintern2026_results/ directory.

## 📊 Visualizing Results
After running your simulations, you can automatically generate comparison plots (e.g., analyzing model accuracy and loss across different activation rates).
```
python plot_results.py
```
Generated graphs will be saved directly into the qintern2026_plots/ directory.