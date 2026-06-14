# Iris Flower Classification using K-Nearest Neighbors (KNN)

## Overview

This project demonstrates a supervised machine learning classification model using the Iris dataset. The objective is to classify Iris flowers into one of three species based on four physical measurements: sepal length, sepal width, petal length, and petal width.

The project follows a complete machine learning workflow, including data preprocessing, model training, prediction, performance evaluation, and hyperparameter tuning.

---

## Dataset

The Iris dataset is a well-known benchmark dataset in machine learning.

* Total Samples: 150
* Features: 4
* Classes: 3

### Flower Species

* Setosa
* Versicolor
* Virginica

### Features Used

* Sepal Length
* Sepal Width
* Petal Length
* Petal Width

---

## Technologies Used

* Python
* Scikit-Learn
* NumPy
* Matplotlib

---

## Project Workflow

### Data Preprocessing

* Loaded the Iris dataset using Scikit-Learn
* Split the dataset into:

  * 80% Training Data
  * 20% Testing Data
* Applied StandardScaler for feature scaling

### Model Development

* Implemented the K-Nearest Neighbors (KNN) classification algorithm
* Trained the model using the training dataset
* Predicted flower species on unseen test data

### Performance Evaluation

The model was evaluated using:

* Accuracy Score
* Confusion Matrix
* Precision
* Recall
* F1 Score

### Hyperparameter Tuning

* Tested multiple K values
* Used the Elbow Method to analyze error rates
* Selected an appropriate K value based on model performance

---

## Results

The trained KNN classifier achieved excellent classification performance on the Iris dataset.

* Accuracy: 100%
* Perfect classification across all three flower species
* Strong Precision, Recall, and F1 Scores

---

## Screenshots

### Accuracy Output

![Accuracy Output](screenshots/accuracy.png)

### Confusion Matrix

![Confusion Matrix](screenshots/confusion_matrix.png)

### Classification Report

![Classification Report](screenshots/classification_report.png)

### Elbow Method Graph

![Elbow Method](screenshots/elbow_method.png)

---

## Key Concepts Demonstrated

* Supervised Learning
* Classification
* Train-Test Split
* Feature Scaling
* K-Nearest Neighbors (KNN)
* Model Evaluation Metrics
* Hyperparameter Tuning
* Overfitting and Underfitting Analysis

---

## Conclusion

This project successfully implements a machine learning classification pipeline using the Iris dataset. Through data preprocessing, model training, evaluation, and hyperparameter tuning, the project demonstrates the practical application of KNN for predictive classification tasks.
