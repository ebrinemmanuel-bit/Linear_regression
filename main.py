import numpy as np
import matplotlib.pyplot as plt

class LinearRegression:

    def __init__(
        self,
        data: np.ndarray,
        label: np.ndarray,
        epochs: int,
        learning_rate: float = 0.01
    ):

        # Convert data into NumPy arrays.
        self.data = np.asarray(data, dtype=float).reshape(-1)
        self.label = np.asarray(label, dtype=float).reshape(-1)

        # Check that every input has a corresponding label.
        if len(self.data) != len(self.label):
            raise ValueError("Data and labels must have same length.")

        if epochs <= 0 or learning_rate <= 0:
            raise ValueError("Epochs and learning_rate > 0 .")

        self.epochs = epochs
        self.lr = learning_rate

        # 1. SPLIT THE DATASET
        # Shuffle the observations before splitting.
        # This prevents the training and testing sets from
        # depending on the original ordering of the dataset.
        rng = np.random.default_rng(42)
        indices = rng.permutation(len(self.data))

        # Use 70% for training and 30% for testing.
        index = int(len(self.data) * 0.7)
        train_indices = indices[:index]
        test_indices = indices[index:]
        self.X_train = self.data[train_indices]
        self.X_test = self.data[test_indices]
        self.y_train = self.label[train_indices]
        self.y_test = self.label[test_indices]

        # 2. INITIALIZE PARAMETERS
        # The model is: y_pred = weight * x + bias
        self.weight = np.random.randn()
        self.bias = np.random.randn()

        # Store the loss after every training epoch.
        self.Loss = []

    # 3. FORWARD PROPAGATION
    def forward(self, x):
        # Calculate predictions using the linear equation:
        # y_pred = wx + b
        return self.weight * x + self.bias


    # 4. GRADIENT DESCENT AND LOSS CALCULATION
    def update(self):
        # Calculate predictions for the training dataset
        predictions = self.forward(self.X_train)

        # Calculate the Loss
        error = predictions - self.y_train
        Loss = np.mean(0.5 * error ** 2)

        # Update the model parameters
        self.weight -= self.lr * np.mean(error * self.X_train)
        self.bias -= self.lr * np.mean(error)
        return Loss



    # 5. PLOTTING FUNCTION
    def draw(self,X_array,Y_array,color,graph_label,xlabel,ylabel,plot_type):
        # Choose between a scatter plot and a line plot.
        if plot_type == "scatter":
            plt.scatter(X_array,Y_array,c=color,label=graph_label)

        else:
            plt.plot(X_array,Y_array,c=color,label=graph_label)

        plt.xlabel(xlabel)
        plt.ylabel(ylabel)
        plt.legend()


    # 6. PREDICTION
    def predict(self):
        # Make predictions using the testing dataset.
        return self.forward(self.X_test)



    # 7. MODEL TRAINING
    def train(self):
      for i in range(self.epochs):
            loss = self.update()
            # Store the loss to monitor convergence.
            self.Loss.append(loss)


    # 8. MODEL EVALUATION AND VISUALIZATION
    def main(self):
        # predictions BEFORE training.
        y_pred0 = self.predict()
        # Train the model.
        self.train()
        # Generate predictions AFTER training.
        y_pred1 = self.predict()
        # Calculate evaluation metrics.


        # Mean square Error.
        MSE = np.mean((self.y_test - y_pred1) ** 2)

        # R square.
        ss_res = np.sum((self.y_test - y_pred1) ** 2)
        ss_tot = np.sum((self.y_test - np.mean(self.y_test)) ** 2)
        r2 = 1 - ss_res / ss_tot

        # Show evaluation results.

        print("\nMODEL EVALUATION")
        print(f"MSE:  {MSE:.4f}")
        print(f"r2: {r2:.4f}")

        # Plot actual observations and model predictions.
        order = np.argsort(self.X_test)
        plt.figure(figsize=(9, 5))

        self.draw(self.X_test,self.y_test,"black","Actual observation",
                  "X data","Y data","scatter")

        self.draw(self.X_test[order],y_pred0[order],"red","Before training",
            "X data","Y data","plot")

        self.draw(self.X_test[order],y_pred1[order],"blue", "After training",
            "X data","Y data","plot")

        plt.title("Linear Regression")
        plt.grid()
        plt.show()


        # Plot training loss.
        plt.figure(figsize=(9, 5))
        self.draw(range(1, self.epochs + 1),self.Loss,"green","Training Loss",
            "Epochs","Half-MSE Loss","plot")

        plt.title("Gradient Descent Convergence")
        plt.grid()
        plt.show()


# 9. GENERATE THE DATASET
# Use a fixed random seed to reproduce the same dataset.
rng = np.random.default_rng(42)
# Generate 100 input observations between 0 and 10.
data = rng.uniform(0, 10, 100)
# Generate random noise with mean 0 and standard deviation 3.
noise = rng.normal(0, 3, 100)
# Generate labels using a known linear relationship:
# y = 7.5x + 20 + noise
label = 7.5 * data + 20 + noise


# 10. VISUALIZE THE ORIGINAL DATASET
plt.figure(figsize=(9, 5))
plt.scatter(data, label, color="blue")
plt.xlabel("Study Hours")
plt.ylabel("Exam Score")
plt.title("Original Dataset")
plt.grid()
plt.show()

if __name__ == "__main__":
    # 11. INITIALIZE AND TRAIN THE MODEL
    model = LinearRegression(
        data=data,
        label=label,
        epochs=10000,
        learning_rate=0.01
    )

    model.main()

    from sklearn.linear_model import LinearRegression as SklearnLR

    # Create the Scikit-learn model
    sk_model = SklearnLR()
    # Train using exactly the same training data
    sk_model.fit(model.X_train.reshape(-1, 1), model.y_train)
    # Generate predictions
    sk_predictions = sk_model.predict(model.X_test.reshape(-1, 1))
    # Compare parameters

    print("\nMODEL COMPARISON")

    print("Your model:")
    print("Weight:", model.weight)
    print("Bias:", model.bias)

    print("\nScikit-learn:")
    print("Weight:", sk_model.coef_[0])
    print("Bias:", sk_model.intercept_)