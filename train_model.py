# train_model.py

import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Step 1: Load the dataset
print("Loading dataset...")
df = pd.read_csv("data/diabetes.csv")

# Step 2: Display basic information
print("\nDataset Shape:", df.shape)
print("\nFirst 5 Rows:")
print(df.head())

# Step 3: Split features and target
X = df.drop("Outcome", axis=1)
y = df["Outcome"]

# Step 4: Split into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining samples:", X_train.shape[0])
print("Testing samples:", X_test.shape[0])

# Step 5: Train the Random Forest model
print("\nTraining model...")

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    max_depth=5
)

model.fit(X_train, y_train)

# Step 6: Make predictions
y_pred = model.predict(X_test)

# Step 7: Evaluate the model
accuracy = accuracy_score(y_test, y_pred)

print("\nModel Evaluation")
print("-" * 30)
print(f"Accuracy: {accuracy:.2%}")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Step 8: Save the trained model
joblib.dump(model, "diabetes_model.pkl")

print("\nModel saved successfully!")
print("File name: diabetes_model.pkl")