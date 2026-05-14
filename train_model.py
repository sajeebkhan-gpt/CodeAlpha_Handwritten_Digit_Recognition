import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC


# Load dataset
digits = load_digits()

X = digits.data
y = digits.target

print("Dataset loaded successfully!")
print("Feature shape:", X.shape)
print("Target shape:", y.shape)
print("Image shape:", digits.images.shape)


# Show sample images and save as figure
plt.figure(figsize=(8, 4))

for i in range(10):
    plt.subplot(2, 5, i + 1)
    plt.imshow(digits.images[i], cmap="gray")
    plt.title(f"Digit: {digits.target[i]}")
    plt.axis("off")

plt.tight_layout()
plt.savefig("sample_digits.png")
plt.close()

print("Sample digit image saved as sample_digits.png")


# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Train-test split completed!")
print("X_train:", X_train.shape)
print("X_test:", X_test.shape)


# Feature scaling
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("Feature scaling completed!")


# Models
models = {
    "Logistic Regression": LogisticRegression(max_iter=2000),
    "Random Forest": RandomForestClassifier(random_state=42),
    "SVM": SVC(probability=True, random_state=42)
}

results = []

best_model = None
best_model_name = ""
best_accuracy = 0


# Train and evaluate models
for name, model in models.items():
    model.fit(X_train_scaled, y_train)

    y_pred = model.predict(X_test_scaled)

    accuracy = accuracy_score(y_test, y_pred)

    results.append({
        "Model": name,
        "Accuracy": accuracy
    })

    print("\n==============================")
    print("Model:", name)
    print("Accuracy:", accuracy)
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    print("Classification Report:")
    print(classification_report(y_test, y_pred))

    if accuracy > best_accuracy:
        best_accuracy = accuracy
        best_model = model
        best_model_name = name


# Save model, scaler, and results
joblib.dump(best_model, "digit_recognition_model.pkl")
joblib.dump(scaler, "digit_scaler.pkl")

results_df = pd.DataFrame(results)
results_df.to_csv("model_comparison_results.csv", index=False)

print("\nBest Model Saved Successfully!")
print("Best Model:", best_model_name)
print("Best Accuracy:", best_accuracy)
print("Model comparison saved as model_comparison_results.csv")