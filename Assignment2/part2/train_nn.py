"""Step 4: try a few settings, keep the best network and save it."""
import pandas as pd

from neural_network import NeuralNetwork, Hyperparameters
from preprocess import Preprocessor, split_data

HIDDEN_NEURONS = [4, 8, 16]
LEARNING_RATES = [0.01, 0.05, 0.1]
EPOCHS = [30, 100]


def main():
    # 1. Prepare the data (the test set is not used in this file)
    train, validation, _ = split_data(pd.read_csv("heart.csv"))
    preprocessor = Preprocessor().fit(train)
    X_train, Y_train = preprocessor.transform(train)
    X_val, Y_val = preprocessor.transform(validation)

    # 2. Train one network for every combination of settings
    best_model, best_loss, best_settings = None, float("inf"), None
    print("hidden  rate  epochs | train loss  val loss | train acc  val acc")

    for hidden in HIDDEN_NEURONS:
        for rate in LEARNING_RATES:
            for epochs in EPOCHS:
                model = NeuralNetwork([len(X_train[0]), hidden, 1],
                                      activations=["sigmoid", "sigmoid"])
                model.train(X_train, Y_train,
                            Hyperparameters(learning_rate=rate, epochs=epochs,
                                            shuffle=True, print_every=0))

                t = model.evaluate(X_train, Y_train)
                v = model.evaluate(X_val, Y_val)
                print(f"{hidden:>6}  {rate:<4}  {epochs:>6} | "
                      f"{t['loss']:>10.4f}  {v['loss']:>8.4f} | "
                      f"{t['accuracy']:>9.1%}  {v['accuracy']:>7.1%}")

                # 3. Keep the network with the lowest validation loss
                if v["loss"] < best_loss:
                    best_model, best_loss = model, v["loss"]
                    best_settings = (hidden, rate, epochs)

    # 4. Save the best network and the preprocessor that belongs to it
    print("\nBest (hidden, rate, epochs):", best_settings)
    print("Validation:", best_model.evaluate(X_val, Y_val))
    best_model.save("heart_model.json")
    preprocessor.save("preprocessor.json")

    # 5. Check that the saved network gives the same answers
    loaded = NeuralNetwork.load("heart_model.json")
    print("Loaded model matches:", loaded.predict(X_val) == best_model.predict(X_val))

    print("\nFirst 5 validation patients (probability -> actual):")
    for x, y in zip(X_val[:5], Y_val[:5]):
        print(f"{loaded.predict([x])[0][0]:.1%} -> {y[0]}")


if __name__ == "__main__":
    main()