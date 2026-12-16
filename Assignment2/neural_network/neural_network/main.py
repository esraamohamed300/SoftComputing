"""Demo: the XNOR problem with the initial weights from the lab example."""
from network import NeuralNetwork, Hyperparameters

def main():
    X = [[0, 0], [0, 1], [1, 0], [1, 1]]
    Y = [[1], [0], [0], [1]]

    # 1. Architecture: bias into the hidden layer, none into the output layer
    model = NeuralNetwork(layer_sizes=[2, 2, 1],
                          activations=["sigmoid", "sigmoid"],
                          use_bias=[True, False])
    model.set_weights([
        [[0.3, -0.9, 1], [-1.2, 1, 1]],
        [[1, 0.8]],
    ])

    # 2. Hyperparameters
    params = Hyperparameters(learning_rate=0.3, epochs=10000, batch_size=1)

    # 3. Train
    model.train(X, Y, params)

    # 4. Evaluate
    print("\nEvaluation:", model.evaluate(X, Y))

    # 5. Predict
    print("\nPredictions:")
    for x, y in zip(X, model.predict(X)):
        print(x, "->", round(y[0], 4)) 
        print("\n model gives the same predictions:",
            Y == model.predict(X))



    # 6. Save and load
    model.save("model.json")
    loaded = NeuralNetwork.load("model.json")
    print("\nLoaded model gives the same predictions:", 
          loaded.predict(X) == model.predict(X))


if __name__ == "__main__":
    main()
