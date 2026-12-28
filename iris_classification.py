
# CodeAlpha Internship - Task 1
# Iris Flower Classification

# Import required libraries
import pandas as pd
from sklearn.datasets import load_iris

# Load the Iris dataset
iris = load_iris()

# Convert dataset into a DataFrame
df = pd.DataFrame(
    iris.data,
    columns=iris.feature_names
)

# Add flower species column
df["species"] = iris.target

# Display dataset information
print("IRIS FLOWER DATASET")
print("-------------------")

print("\nFirst five records:")
print(df.head())

print("\nDataset shape:")
print(df.shape)
print("\nFlower species:")
print(iris.target_names)

print("\nSpecies distribution:")
print(df["species"].value_counts().sort_index())


# STEP 5: Exploratory Data Analysis (EDA)

import matplotlib.pyplot as plt
import seaborn as sns

# Display dataset information
print("\nDATASET INFORMATION")
print(df.info())

# Statistical summary
print("\nSTATISTICAL SUMMARY")
print(df.describe())

# Check missing values
print("\nMISSING VALUES")
print(df.isnull().sum())

# Convert species numbers into names
df["species_name"] = df["species"].map(
    dict(enumerate(iris.target_names))
)

# Visualization 1: Species distribution
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="species_name")
plt.title("Distribution of Iris Flower Species")
plt.xlabel("Flower Species")
plt.ylabel("Count")
plt.show()

# Visualization 2: Petal measurements
plt.figure(figsize=(8, 5))
sns.scatterplot(
    data=df,
    x="petal length (cm)",
    y="petal width (cm)",
    hue="species_name"
)
plt.title("Petal Length vs Petal Width")
plt.show()

# Visualization 3: Sepal measurements
plt.figure(figsize=(8, 5))
sns.scatterplot(
    data=df,
    x="sepal length (cm)",
    y="sepal width (cm)",
    hue="species_name"
)
plt.title("Sepal Length vs Sepal Width")
plt.show()

print("\nEDA COMPLETED SUCCESSFULLY!")


# STEP 6: Split Dataset into Training and Testing Data

from sklearn.model_selection import train_test_split

# Select input features
X = iris.data

# Select target labels
y = iris.target

# Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Display dataset sizes
print("\nTRAINING AND TESTING DATA")
print("-------------------------")

print("Total records:", len(X))
print("Training records:", len(X_train))
print("Testing records:", len(X_test))

print("\nDataset splitting completed successfully!")


# STEP 7: Train the Machine Learning Model

from sklearn.ensemble import RandomForestClassifier

# Create Random Forest model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# Train the model
model.fit(X_train, y_train)

print("\nMODEL TRAINING COMPLETED SUCCESSFULLY!")

# Display model details
print("Algorithm: Random Forest Classifier")
print("Number of decision trees:", 100)


# STEP 8: Evaluate Model Performance

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)

# Predict flower species using testing data
y_pred = model.predict(X_test)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nMODEL EVALUATION RESULTS")
print("------------------------")

print(f"Model Accuracy: {accuracy * 100:.2f}%")

# Display confusion matrix
cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:")
print(cm)

# Display classification report
print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        target_names=iris.target_names
    )
)

# Visualize confusion matrix
disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=iris.target_names
)

disp.plot(cmap="Blues")
plt.title("Iris Flower Classification Confusion Matrix")
plt.show()

print("\nMODEL EVALUATION COMPLETED!")


# STEP 9: Predict New Iris Flower Species

print("\nNEW FLOWER PREDICTION")
print("---------------------")

# New flower measurements
# [sepal length, sepal width, petal length, petal width]

new_flower = [[5.1, 3.5, 1.4, 0.2]]

# Predict species
prediction = model.predict(new_flower)

# Get predicted flower name
predicted_species = iris.target_names[prediction[0]]

print("Flower Measurements:", new_flower[0])
print("Predicted Flower Species:", predicted_species)

print("\nPrediction completed successfully!")


# STEP 10: Interactive Iris Flower Prediction

print("\n===================================")
print("     IRIS FLOWER CLASSIFIER")
print("===================================")

try:
    # Get measurements from user
    sepal_length = float(input("Enter Sepal Length (cm): "))
    sepal_width = float(input("Enter Sepal Width (cm): "))
    petal_length = float(input("Enter Petal Length (cm): "))
    petal_width = float(input("Enter Petal Width (cm): "))

    # Prepare input data
    user_input = [[
        sepal_length,
        sepal_width,
        petal_length,
        petal_width
    ]]

    # Predict flower species
    result = model.predict(user_input)

    # Get species name
    flower_name = iris.target_names[result[0]]

    # Display result
    print("\n===================================")
    print("       PREDICTION RESULT")
    print("===================================")
    print("Predicted Flower:", flower_name.upper())

    # Display prediction probabilities
    probabilities = model.predict_proba(user_input)[0]

    print("\nPrediction Probabilities:")
    for name, probability in zip(
        iris.target_names, probabilities
    ):
        print(f"{name}: {probability * 100:.2f}%")

    print("\nPrediction completed successfully!")

except ValueError:
    print("Please enter valid numerical measurements.")
