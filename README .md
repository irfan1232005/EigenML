# EigenML

**Building Machine Learning from First Principles.**

EigenML is a from-scratch machine learning project written in **C/C++**. Its goal is to understand how machine learning algorithms work internally by implementing their mathematics, core computations, and optimization procedures rather than relying on ready-made machine learning libraries.

The project begins with the **UCI Student Performance Dataset** as a practical learning and experimentation dataset. The long-term goal is to build a small, understandable collection of machine learning algorithms that can be reused and tested on other datasets.

> **Project status:** Learning project — implementations and experiments are being developed incrementally. Algorithms listed below are planned topics, not a claim that they are already implemented.

---

## Project Goals

- Implement machine learning algorithms from scratch in C/C++.
- Derive and understand the mathematics behind each algorithm before implementing it.
- Learn how data is represented, transformed, and processed internally.
- Implement optimization methods and understand how they update model parameters.
- Compare algorithms using appropriate evaluation metrics.
- Study the effect of hyperparameters, regularization, kernels, and model complexity.
- Keep implementations modular, readable, testable, and independent of high-level ML libraries.

## Dataset: UCI Student Performance

EigenML uses the [Student Performance dataset from the UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/320/student+performance) for its initial experiments.

The dataset contains student demographic, social, and school-related attributes, along with academic performance grades. It provides a useful setting for exploring both regression and classification tasks.

Possible experiments include:

- Predicting a student's final grade as a regression task.
- Predicting a grade category as a classification task.
- Exploring relationships between student attributes and academic outcomes.
- Comparing model performance and understanding where different algorithms succeed or struggle.

Data preparation, feature selection, encoding, scaling, and train/validation/test splitting will be documented as part of the project. Data leakage will be avoided by fitting preprocessing steps on training data only.

## Algorithms and Topics

The following is the planned learning and implementation scope. The order may change as the project develops.

### 1. Data handling and mathematical foundations

- Dataset loading and parsing
- Vectors, matrices, and basic linear algebra operations
- Matrix multiplication, transpose, and useful decompositions
- Descriptive statistics and exploratory data analysis
- Missing-value handling and categorical-feature encoding
- Feature scaling and normalization
- Training, validation, and test splits

### 2. Regression

- Ordinary Least Squares (OLS)
- Linear Regression
- Ridge Regression (L2 regularization)
- Lasso Regression (L1 regularization)
- Partial Least Squares (PLS) Regression

Topics to explore: least-squares estimation, normal equations, numerical stability, regularization, feature dependence, and model evaluation.

### 3. Classification

- Logistic Regression
- Softmax Regression (multiclass logistic regression)
- K-Nearest Neighbors (KNN)
- Support Vector Machines (SVM)
- Kernel SVM
- Random Forest

Topics to explore: decision boundaries, distance metrics, probability estimation, margins, kernels, tree construction, and ensemble learning.

### 4. Unsupervised Learning

- K-Means Clustering

Topics to explore: distance measures, centroid initialization, assignment and update steps, convergence, and clustering evaluation.

### 5. Neural Networks

- Artificial Neural Networks (ANNs)
- Forward propagation
- Activation functions
- Loss functions
- Backpropagation
- Parameter initialization and training

### 6. Optimization

- Batch Gradient Descent
- Stochastic Gradient Descent (SGD)
- Mini-batch Gradient Descent
- Momentum
- RMSProp
- Adam

Optimization methods will be studied through their update equations and implemented where appropriate for the models in EigenML.

---

## Learning Approach

Each algorithm will be developed using a consistent process:

1. **Understand the problem:** identify the task, assumptions, inputs, and outputs.
2. **Derive the mathematics:** write down the objective or loss function and derive the important equations.
3. **Implement the core operations:** translate the mathematics into clear C/C++ code.
4. **Test with small examples:** verify calculations against hand-worked examples and known properties.
5. **Train on the dataset:** run experiments using a reproducible data split and preprocessing pipeline.
6. **Evaluate:** use suitable metrics and inspect errors, not just a single score.
7. **Experiment:** vary hyperparameters and compare models to understand their behaviour.

The emphasis is on understanding and correctness, not just obtaining the highest prediction score.

## Evaluation Metrics

Metrics will depend on the task.

**Regression**

- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- Coefficient of determination (R²)

**Classification**

- Accuracy
- Precision
- Recall
- F1-score
- Confusion matrix

**Clustering**

- Within-cluster sum of squares (WCSS / inertia)
- Other suitable clustering metrics where appropriate

## Technology

- **Primary languages:** C and C++
- **Dataset:** UCI Student Performance
- **Build system:** to be selected as the project structure develops
- **Testing:** small deterministic test cases and dataset-level experiments

The objective is to implement the algorithms' core logic directly. High-level machine learning libraries will not be used as substitutes for the implementations. Basic development tools and carefully selected utilities may be used for tasks such as compilation, testing, plotting, or data inspection.

## Planned Project Structure

The directory layout may evolve, but a possible structure is:

```text
EigenML/
├── data/
│   ├── raw/
│   └── processed/
├── docs/
│   ├── mathematics/
│   └── experiments/
├── include/
│   └── eigenml/
├── src/
│   ├── data/
│   ├── math/
│   ├── preprocessing/
│   ├── regression/
│   ├── classification/
│   ├── clustering/
│   ├── neural_networks/
│   └── optimization/
├── tests/
├── examples/
├── CMakeLists.txt
└── README.md
```

This is a proposed structure; folders and modules will be added as the corresponding components are implemented.

## Development Roadmap

- [ ] Set up the C/C++ project structure and build system.
- [ ] Load and inspect the UCI Student Performance dataset.
- [ ] Implement and test foundational vector and matrix operations.
- [ ] Implement preprocessing utilities.
- [ ] Implement OLS and Linear Regression.
- [ ] Implement Ridge and Lasso Regression.
- [ ] Implement Logistic and Softmax Regression.
- [ ] Implement KNN and K-Means.
- [ ] Implement SVM and kernel methods.
- [ ] Implement Random Forest.
- [ ] Implement an ANN with backpropagation.
- [ ] Implement and compare optimization algorithms.
- [ ] Document experiments, results, and lessons learned.

Progress will be updated as implementations are completed and tested.

## Guiding Principle

> Don't just use the algorithm. Understand the mathematics, implement the mechanics, and learn why it works.

**EigenML — Machine Learning, from the inside out.**
