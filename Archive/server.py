'''


Not used in the current version of the code, but kept for reference.





import flwr as fl

# Define a custom aggregation function for evaluation metrics
def weighted_average(metrics):
    accuracies = [num_examples * m["accuracy"] for num_examples, m in metrics]
    examples = [num_examples for num_examples, _ in metrics]
    
    # Global Accuracy
    return {"accuracy": sum(accuracies) / sum(examples)}

def main():
    strategy = fl.server.strategy.FedAvg(
        fraction_fit=1.0, 
        fraction_evaluate=1.0, 
        min_fit_clients=2,  
        min_available_clients=2,
        # Function to aggregate evaluation metrics from clients
        evaluate_metrics_aggregation_fn=weighted_average,   
    )

    print("Main server running, waiting for clients...")
 
    fl.server.start_server(
        server_address="0.0.0.0:8080",
        config=fl.server.ServerConfig(num_rounds=3), 
        strategy=strategy,
    )

if __name__ == "__main__":
    main()

'''