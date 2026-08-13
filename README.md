# Simulated-Entanglement-Inspired-Communication-for-Federated-QML-Systems
This repository contains the source code and experimental framework for our researched project developed during the Qintern2026 program and is planned to continue being worked on for eventual publication. It implements a hybrid Quantum-Classical Federated Learning enviroment (FQML), utilizing a simulated entaglement-ispired communication layer using shared seeds to reduce both classical communication overhead and theoretical quantum computational cost.

# 👥 Team
* Members: Christodoulopoulos Michail, Kallonis Fotios  
* Mentors: Ioannis Theodonis, Nouhaila Innan

# 🎯 Abstract & Motivation
Federated Quantum Machine Learning systems are challenged when it comes to communication overhead and execution costs on Quantum Processing Units (QPUs).Standard gradient calculation models on physical hardware via the parameter-shift rule requires $2N$ circuit evaluations for $N$ parameters. 
This project introduces the Seed-Synchronized Sparse Quantum Federated Learning algorithm. By establishing a shared random seed across the federated network, both the server and clients independently generate identical binary masks (simulated entanglement). This synchronization allows clients to perform selective (sparse) quantum training, freezing specific parameterized quantum gates and transmitting only the updated weights back to the server.

# Key Contributions
* Communication Efficiency: Clients transmit only a fraction ($K < N$) of the quantum parameters per round, significantly reducing uplink payload. 
* Quantum Computational Sparsity: Theoretically reduces the local quantum evaluations from $O(N)$ to $O(K)$ by targeting only the active parameters designated by the shared mask.
* Decoupled Architecture: Utilizes a highly optimized hybrid model, combining classical feature extraction and classification layers with a PennyLane-based Parameterized Quantum Circuit (PQC). 