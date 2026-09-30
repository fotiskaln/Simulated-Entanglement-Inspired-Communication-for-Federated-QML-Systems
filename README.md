# ⚛️ Simulated-Entanglement-Inspired-Communication for Federated QML Systems

This repository contains the source code and experimental framework for our research project developed during the Qintern2026 program. It implements a hybrid Quantum-Classical Federated Learning environment (FQML), utilizing a **seed-synchronized sparse communication layer** to drastically reduce the theoretical and practical quantum computational cost (circuit executions) on simulated or physical hardware.

## 👥 Team
* **Members:** Christodoulopoulos Michail, Kallonis Fotios  
* **Mentors:** Ioannis Theodonis, Nouhaila Innan

## 🎯 Abstract & Motivation
Federated Quantum Machine Learning (FQML) systems are fundamentally bottlenecked by execution costs on Quantum Processing Units (QPUs). Standard gradient calculation on physical hardware via the parameter-shift rule requires $2N+1$ circuit evaluations for $N$ parameters per step. In an FQML setting, this execution bottleneck far outweighs classical network bandwidth limits.

This project introduces the **Seed-Synchronized Sparse Quantum Federated Learning** algorithm. By establishing a shared random seed across the federated network, both the server and clients independently generate identical binary masks. This synchronization allows clients to perform selective (sparse) quantum training, freezing specific parameterized quantum gates. By physically detaching the frozen parameters from the autodiff tape, we bypass their parameter-shift execution entirely, reducing the local quantum computational cost while maintaining global convergence.

### Key Contributions
* **Quantum Computational Sparsity:** Achieves actual, measurable reduction in local quantum evaluations from $\mathcal{O}(N)$ to $\mathcal{O}(K)$ by targeting only the $K$ active parameters designated by the shared mask, rather than simply masking classical gradients.
* **Stateful Masked Adam:** Custom local optimizer implementation that guarantees *exactly zero* momentum-induced drift for frozen parameters across federated rounds.
* **Non-IID Resilience:** Integrates a masked **FedProx** strategy to combat severe client drift caused by extreme data heterogeneity (Dirichlet partitioning).
* **Decoupled Evaluation:** Supports distinct differentiation methods (`parameter-shift` for exact hardware cost modeling and `adjoint` for accelerated simulator-based accuracy evaluations).

## 🏗️ Algorithm Execution Flow
1. **Server Broadcast:** The server broadcasts the global model weights and the current communication round $t$ (which acts as the deterministic shared seed).
2. **Synchronized Mask Generation:** All nodes use the seed $t$ to initialize a PRNG, generating an identical binary mask with exactly $K$ active quantum indices based on the defined `activation_rate`.
3. **Sparse Quantum Training & FedProx:** Clients locally train the hybrid model. Frozen parameters are passed as constants, forcing the `parameter-shift` rule to evaluate only the active parameters. FedProx controls divergence.
4. **Payload Extraction:** Clients transmit their classical weights and only the $K$ updated quantum parameter values.
5. **Decompression & Aggregation:** The server reconstructs the sparse updates using the identical mask and aggregates them via weighted FedAvg.

## ⚙️ Installation & Requirements
The project is optimized for execution on **Google Colab Pro+** (using High RAM CPU instances to maximize parallel Ray actors) or a WSL environment. 

Ensure you have Python 3.11+ installed. If running locally, create a virtual environment:
```bash
python3 -m venv qml_env
source qml_env/bin/activate
```

### Colab / Local Dependencies Installation:

```Bash
pip install flwr[simulation]==1.33.0 flwr-datasets[vision] PennyLane==0.36.0
pip install autoray==0.6.12
pip install pennylane-lightning
```
*(Note: We utilize CPU-bound lightning.qubit to safely oversubscribe execution across parallel Ray workers without CUDA/GPU memory collisions).*

## 🚀 Running the Simulation
To execute the hardened FQML simulation (simulation_10.py), use the CLI arguments to control the environment. We recommend using adjoint for fast accuracy experiments and parameter-shift solely for cost verification.

Example: Accuracy Experiment (Fast Simulator)

```Bash
python simulation_10.py --clients 8 --rounds 50 --local_steps 100 \
  --activation_rate 0.5 --partitioning dirichlet --alpha 0.3 \
  --eval_every 5 --diff_method adjoint
```

### Key Arguments:
--clients: Total number of federated clients (default: 10).

--activation_rate: The fraction of active quantum parameters per round (e.g., 0.25 for 25% active).

--rounds: Total number of federated communication rounds.

--local_steps: Number of local batches processed per round.

--partitioning: Data split strategy (dirichlet, natural, iid).

--diff_method: Use adjoint for fast convergence testing, or parameter-shift for hardware-realistic execution counting.

--eval_every: Run the evaluation suite every N rounds to save wall-clock time.

*Results (config.json, history.json, and .npz weights) are automatically generated and saved in dynamically named timestamped folders under the qintern2026_results/ directory.*

## 🖼️ Visuals
In the folder "plots" there are executable MATLAB scripts with PNGs of their results

## 📏 Data
In the folder "Data_Collected" you can find the data used for the report and the presentation