"""A different problem, same library: learn y = (a + b) / 2."""
from neural_network import NeuralNetwork, Hyperparameters

X = [[a / 5, b / 5] for a in range(6) for b in range(6)]
Y = [[(a + b) / 2] for a, b in X]

model = NeuralNetwork([2, 4, 1], activations=["tanh", "linear"])
model.train(X, Y, Hyperparameters(learning_rate=0.05, epochs=500,
                                  shuffle=True, print_every=100))

model.save("model1.json")
print(model.evaluate(X, Y, task="regression"))
print(model.predict([[0.3, 0.7]]))   # should be close to 0.5
