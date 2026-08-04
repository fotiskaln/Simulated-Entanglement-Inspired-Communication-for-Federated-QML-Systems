'''
import flwr as fl
import numpy as np

from src.quantum_models.qnn_pennylane import build_hybrid_model

def load_dummy_data():
    X_train = np.random.rand(100, 113) 
    y_train = np.random.randint(0, 2, 100)
    X_test = np.random.rand(20, 113)
    y_test = np.random.randint(0, 2, 20)
    return (X_train, y_train), (X_test, y_test)

class FlowerClient(fl.client.NumPyClient):
    def __init__(self, model, x_train, y_train, x_test, y_test):
        self.model = model
        self.x_train = x_train
        self.y_train = y_train
        self.x_test = x_test
        self.y_test = y_test

    def get_parameters(self, config):
        return self.model.get_weights()

    def fit(self, parameters, config):
        self.model.set_weights(parameters)
        self.model.fit(self.x_train, self.y_train, epochs=1, batch_size=32, verbose=0)
        
        return self.model.get_weights(), len(self.x_train), {}

    def evaluate(self, parameters, config):
        self.model.set_weights(parameters)
        
        loss, accuracy = self.model.evaluate(self.x_test, self.y_test, verbose=0)
        
        return float(loss), len(self.x_test), {"accuracy": float(accuracy)}

def main():
    (X_train, y_train), (X_test, y_test) = load_dummy_data()
 
    model = build_hybrid_model(X_train.shape[1])

    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    
    client = FlowerClient(model, X_train, y_train, X_test, y_test)
    fl.client.start_client(server_address="127.0.0.1:8080", client=client.to_client())

if __name__ == "__main__":
    main()
    '''