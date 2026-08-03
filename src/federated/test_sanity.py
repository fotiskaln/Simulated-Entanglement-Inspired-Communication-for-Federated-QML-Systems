import numpy as np
from shared_seed import client_measurement, server_reconstruction_and_aggregation

def test_shared_seed_logic():
    print("=== Testing Shared Seed Logic ===")
    
    # 1. Φτιάχνουμε "ψεύτικα" βάρη όπως αυτά που βγάζει το Keras
    dummy_client_weights = [
        np.array([[1.0, 2.0], [3.0, 4.0]]), # Έστω ένα layer 2x2
        np.array([0.5, 0.5])                # Έστω ένα bias layer 2 στοιχείων
    ]
    original_shapes = [w.shape for w in dummy_client_weights]
    
    print(f"Original Shapes: {original_shapes}")
    
    # 2. Client Side: Measurement
    measurement, total_params = client_measurement(dummy_client_weights, seed=42)
    print(f"\n[Client] Measurement generated: {measurement}")
    print(f"[Client] Total parameters: {total_params}")
    
    # 3. Server Side: Reconstruction & Aggregation
    # Προσομοίωση ότι έχουμε 1 client για το test
    client_measurements_list = [(measurement, total_params)]
    
    aggregated_weights = server_reconstruction_and_aggregation(
        client_measurements_list, 
        original_shapes, 
        seed=42
    )
    
    print("\n[Server] Reconstructed Shapes:")
    for w in aggregated_weights:
        print(w.shape)
        
    print("\n[Server] Reconstructed Weights (Approximation):")
    for w in aggregated_weights:
        print(w)

if __name__ == "__main__":
    test_shared_seed_logic()