# Machine Learning Course Assignment
This repository is the submission for my machine learning course assignment, which completes 2 core code files as required by the course, and implements the corresponding algorithm functions.

## 1. File Description
### Core Code Files
1. `my_linear_regression_and_logistic_regression_with_L1_L2_regularizations_and_SGD.py`
   - Implements linear regression and logistic regression with L1, L2 regularization
   - Includes two versions: Batch Gradient Descent (GD) and Stochastic Gradient Descent (SGD)
2. `my_nn_with_Sigmoid_Layer_and_Leaky_ReLu_Layer_and_GeLU_Layer_qyx.py`
   - Implements a fully connected neural network with 3 activation layers: Sigmoid, LeakyReLU and GeLU
   - Completes training and validation of the classification task based on the MNIST dataset

### Required Datasets
Before running the code, please put the following 4 dataset files in the same folder as the code:
- `Salary_Data.csv` (for linear regression task)
- `Social_Network_Ads.csv` (for logistic regression task)
- `mnist_train.csv` (for neural network training)
- `mnist_test.csv` (for neural network testing)

## 2. Implementation Approach
### 1. Linear Regression & Logistic Regression Code
1. Developed completely based on the base code provided by the instructor, retaining the original core framework of batch gradient descent, variable names and code structure
2. Added 3 types of regularization terms (L1, L2, L1+L2) in the gradient calculation part. The regularization type can be switched via parameters to avoid model overfitting
3. Implemented an additional Stochastic Gradient Descent (SGD) version. The difference from GD is: SGD updates parameters with a single sample each time, and shuffles the dataset in each training epoch, which has a faster training speed
4. Retained the original code for dataset loading, train-test split and visualization from the instructor. After running, the model metrics will be printed directly in the console, and the result visualization plots will pop up at the same time

### 2. Neural Network with Activation Layers Code
1. Fully reused the base code of the MNIST fully connected neural network provided by the instructor, retaining all the logic of the Layer base class, Dense fully connected layer, ReLU layer, data loading, forward and backward propagation
2. Hand-wrote three activation layers (Sigmoid, LeakyReLU, GeLU) as required by the assignment. Each layer has forward propagation and backward propagation code, which complies with the calculation rules of backpropagation
3. Modified the training function to support one-click switching between different activation layers via parameters, which is convenient for comparing the training effects of different activation functions
4. The main function will train the network with three activation layers in turn. The loss, training set accuracy and validation set accuracy will be printed in each training epoch, so the performance difference of different activation functions can be seen directly

## 3. How to Run
1. First install the required Python dependency libraries, run the following command in the terminal:
2. Put the 4 csv dataset files in the same folder as the code
3. Run the corresponding code file:
   - Run linear & logistic regression code: `python my_linear_regression_and_logistic_regression_with_L1_L2_regularizations_and_SGD.py`
   - Run neural network code: `python my_nn_with_Sigmoid_Layer_and_Leaky_ReLu_Layer_and_GeLU_Layer.py`

## 4. Running Results
- Linear & Logistic Regression Code: The MSE and accuracy of the GD and SGD versions will be printed in the console, and the visualization plots of fitting results and classification boundaries will pop up
- Neural Network Code: The training process of the network with three activation functions will be printed in the console in turn, including the loss and accuracy of each epoch, which can be used to directly compare the training effects of different activation functions