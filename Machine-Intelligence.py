import numpy as np

# Activation function: Sigmoid
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

# Derivative of sigmoid for backprop
def sigmoid_derivative(x):
    return x * (1 - x)

# Input dataset (4 examples, 3 features each)
X = np.array([[0, 0, 1],
              [0, 1, 1],
              [1, 0, 1],
              [1, 1, 1]])

# Output dataset (4 examples, 1 output each)
y = np.array([[0], [1], [1], [0]])

# Seed random numbers for reproducibility
np.random.seed(42)

# Initialize weights randomly with mean 0
weights_input_hidden = 2 * np.random.random((3, 4)) - 1
weights_hidden_output = 2 * np.random.random((4, 1)) - 1

# Learning rate
lr = 0.1

# Training loop
for iteration in range(10000):
    # Forward propagation
    input_layer = X
    hidden_layer_input = np.dot(input_layer, weights_input_hidden)
    hidden_layer_output = sigmoid(hidden_layer_input)
    
    output_layer_input = np.dot(hidden_layer_output, weights_hidden_output)
    output_layer_output = sigmoid(output_layer_input)
    
    # Calculate error
    error = y - output_layer_output
    
    # Backpropagation
    output_delta = error * sigmoid_derivative(output_layer_output)
    hidden_error = output_delta.dot(weights_hidden_output.T)
    hidden_delta = hidden_error * sigmoid_derivative(hidden_layer_output)
    
    # Update weights
    weights_hidden_output += hidden_layer_output.T.dot(output_delta) * lr
    weights_input_hidden += input_layer.T.dot(hidden_delta) * lr

# Results
print("Predicted Output after training:")
print(np.round(output_layer_output, 3))