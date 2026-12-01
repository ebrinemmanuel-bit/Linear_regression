# Linear regression

A project that trains a linear regression model with
gradient descent using NumPy. It generates sample study-hours and exam-score
data, then compares the model with scikit-learn.

## What it does
- Splits the generated data into training and test sets.
- Trains a model using gradient descent.
- Reports test MSE and R².
- Plots the data, predictions before and after training, and training loss.

## Requirements
NumPy, Matplotlib, and scikit-learn.

## Run
Install the requirements:

```bash
python -m pip install numpy matplotlib scikit-learn
```

Then run:

```bash
python main.py
```