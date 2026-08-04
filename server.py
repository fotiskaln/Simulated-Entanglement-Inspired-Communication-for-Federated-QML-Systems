'''
import flwr as fl

def main():
    strategy = fl.server.strategy.FedAvg(
        fraction_fit=1.0, 
        fraction_evaluate=1.0, 
        min_fit_clients=2,  
        min_available_clients=2,   
    )

    print("Main serer running, waiting for clients...")
 
    fl.server.start_server(
        server_address="0.0.0.0:8080",
        config=fl.server.ServerConfig(num_rounds=3), 
        strategy=strategy,
    )

if __name__ == "__main__":
    main()
    '''