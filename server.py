'''import flwr as fl

def main():
    # Ορισμός της κλασικής στρατηγικής FedAvg
    strategy = fl.server.strategy.FedAvg(
        fraction_fit=1.0,  # Ποσοστό των clients που θα εκπαιδευτούν σε κάθε γύρο
        fraction_evaluate=1.0,  # Ποσοστό των clients που θα αξιολογηθούν
        min_fit_clients=2,  # Ελάχιστος αριθμός clients για να ξεκινήσει το training
        min_available_clients=2,  # Ελάχιστος αριθμός clients που πρέπει να συνδεθούν
    )

    print("Ξεκινάει ο Κεντρικός Server. Περιμένει συνδέσεις από Clients...")
    
    # Εκκίνηση του server στην προεπιλεγμένη θύρα 8080
    fl.server.start_server(
        server_address="0.0.0.0:8080",
        config=fl.server.ServerConfig(num_rounds=3), # Δοκιμαστικά 3 γύροι επικοινωνίας
        strategy=strategy,
    )

if __name__ == "__main__":
    main()'''