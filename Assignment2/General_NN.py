
import math
import random


# =========================
# 1. Activation Function
# =========================

def sigmoid(x):
    return 1 / (1 + math.exp(-x))


def sigmoid_derivative(output):
    return output * (1 - output)


# =========================
# 2. Forward Propagation
# =========================

def forward(inputs, weights, bias_layers):

    activations = [inputs[:]]

    for layer_index in range(len(weights)):

        previous = activations[-1][:]

        if bias_layers[layer_index]:
            previous.insert(0, 1)

        current = []

        for neuron_weights in weights[layer_index]:

            net = 0

            for i in range(len(previous)):
                net += neuron_weights[i] * previous[i]

            current.append(sigmoid(net))

        activations.append(current)

    return activations


# =========================
# 3. Calculate Loss
# =========================

def calculate_loss(predicted, actual):

    loss = 0

    for i in range(len(actual)):
        error = predicted[i] - actual[i]
        loss += (error ** 2) / 2

    return loss


# =========================
# 4. Backpropagation
# =========================

def backpropagation(activations, actual, weights,
                    learning_rate, bias_layers):

    deltas = [None] * len(weights)

    # Output Layer Delta 

    output = activations[-1]

    deltas[-1] = []

    for k in range(len(output)):

        error = output[k] - actual[k]

        delta = error * sigmoid_derivative(output[k])

        deltas[-1].append(delta)

    # Hidden Layers Delta

    for layer in range(len(weights) - 2, -1, -1):

        current = activations[layer + 1]
        next_weights = weights[layer + 1]
        next_deltas = deltas[layer + 1]

        deltas[layer] = []

        for j in range(len(current)):

            error = 0

            for k in range(len(next_deltas)):
                weight_index = j + (1 if bias_layers[layer + 1] else 0)

                error += next_deltas[k] * next_weights[k][weight_index]

            delta = error * sigmoid_derivative(current[j])

            deltas[layer].append(delta)

    # Update Weights

    for layer in range(len(weights)):

        previous = activations[layer][:]

        if bias_layers[layer]:
            previous.insert(0, 1)

        for j in range(len(weights[layer])):

            for i in range(len(weights[layer][j])):

                weights[layer][j][i] -= (
                    learning_rate * deltas[layer][j] * previous[i]
                )


# =========================
# 5. Initialize Network
# =========================

def initialize_weights(layer_sizes, bias_layers):

    weights = []

    for layer in range(1, len(layer_sizes)):

        number_of_neurons = layer_sizes[layer]
        number_of_inputs = layer_sizes[layer - 1]

        if bias_layers[layer - 1]:
            number_of_inputs += 1

        layer_weights = []

        for j in range(number_of_neurons):

            neuron_weights = [
                random.uniform(-1, 1)
                for i in range(number_of_inputs)
            ]

            layer_weights.append(neuron_weights)

        weights.append(layer_weights)

    return weights


# =========================
# 6. Training
# =========================

def train(X, Y, layer_sizes, epochs, learning_rate,
          bias_layers, initial_weights=None):

    if initial_weights is None:
        weights = initialize_weights(layer_sizes, bias_layers)
    else:
        weights = [
            [neuron[:] for neuron in layer]
            for layer in initial_weights
        ]

    for epoch in range(epochs):

        total_loss = 0

        for x, y in zip(X, Y):

            # Forward
            activations = forward(x, weights, bias_layers)

            predicted = activations[-1]

            total_loss += calculate_loss(predicted, y)

            # Backward + Update
            backpropagation(
                activations, y, weights,
                learning_rate, bias_layers
            )

        average_loss = total_loss / len(X)

        if (epoch + 1) % 100 == 0:
            print("Epoch:", epoch + 1,
                  "Loss:", average_loss)

    return weights


# =========================
# 7. Testing / Prediction
# =========================

def predict(X, weights, bias_layers):

    predictions = []

    for x in X:

        activations = forward(x, weights, bias_layers)

        predictions.append(activations[-1])

    return predictions


# =========================
# 8. Main
# =========================

X = [
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
]

Y = [
    [1],
    [0],
    [0],
    [1]
]

# 2 Inputs, 2 Hidden Neurons, 1 Output
layer_sizes = [2, 2, 1]

# Bias in Hidden Layer, no Bias in Output Layer
bias_layers = [True, False]

learning_rate = 0.3
epochs = 10000

# Initial weights from the lab example
initial_weights = [
    [
        [0.3, -0.9, 1],
        [-1.2, 1, 1]
    ],
    [
        [1, 0.8]
    ]
]

trained_weights = train(
    X, Y,
    layer_sizes,
    epochs,
    learning_rate,
    bias_layers,
    initial_weights
)

print("\nPredictions:")

results = predict(X, trained_weights, bias_layers)

for x, result in zip(X, results):
    print(x, "->", result)

print("\nFinal Weights:")
print(trained_weights)
