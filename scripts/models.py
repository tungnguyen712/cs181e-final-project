from pathlib import Path

import pandas as pd

# Project folders (paths work no matter where the script is run from)
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
SAVED_MODELS = ROOT / "saved_models"
RESULTS = ROOT / "results"

# Load the dataset
df = pd.read_csv(DATA / "deceptive-opinion.csv")

# Inspect the first five rows
print(df.head())

# Check the size of the dataset
print("Dataset shape:", df.shape)

# Check the column names
print("Columns:", df.columns.tolist())

# Count genuine and deceptive reviews
print(df["deceptive"].value_counts())

# Check for missing values
print("\nMissing values:")
print(df.isnull().sum())

# Check for duplicate review texts
print("\nDuplicate reviews:")
print(df["text"].duplicated().sum())


# Check whether identical reviews have conflicting labels
conflicts = df.groupby("text")["deceptive"].nunique()
conflicting_texts = conflicts[conflicts > 1].index

# Remove reviews with conflicting labels, if any
df = df[~df["text"].isin(conflicting_texts)].copy()

# Remove duplicate reviews
df = df.drop_duplicates(subset="text").copy()

# Convert labels into numbers
df["label"] = df["deceptive"].map({
    "truthful": 0,
    "deceptive": 1
})

# Define input and target
X = df["text"]
y = df["label"]

# Inspect cleaned data
print("\nConflicting review texts:", len(conflicting_texts))
print("Cleaned dataset shape:", df.shape)

print("\nLabel distribution:")
print(y.value_counts())

print("\nSample cleaned data:")
print(df[["text", "label"]].head())


from sklearn.model_selection import train_test_split

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

# Inspect the training and testing sets
print("\nTraining set size:", len(X_train))
print("Testing set size:", len(X_test))

print("\nTraining label distribution:")
print(y_train.value_counts())

print("\nTesting label distribution:")
print(y_test.value_counts())


from sklearn.feature_extraction.text import TfidfVectorizer

# Create the TF-IDF vectorizer
vectorizer = TfidfVectorizer()

# Convert training reviews into numerical features
X_train_tfidf = vectorizer.fit_transform(X_train)

# Convert testing reviews into numerical features
X_test_tfidf = vectorizer.transform(X_test)

# Inspect the converted data
print("\nTF-IDF training shape:", X_train_tfidf.shape)
print("TF-IDF testing shape:", X_test_tfidf.shape)

# Display some words from our vocabulary
print("\nSample vocabulary:")
print(vectorizer.get_feature_names_out()[:20])


from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

# Create the Naive Bayes model
nb_model = MultinomialNB()

# Train the model
nb_model.fit(X_train_tfidf, y_train)

# Make predictions on the testing data
nb_predictions = nb_model.predict(X_test_tfidf)

# Calculate accuracy
nb_accuracy = accuracy_score(y_test, nb_predictions)

# Display results
print("\nNaive Bayes Results:")
print("Accuracy:", nb_accuracy)

print("\nFirst 10 predictions:")
print(nb_predictions[:10])

print("\nFirst 10 actual labels:")
print(y_test.iloc[:10].tolist())


from sklearn.linear_model import LogisticRegression

# Create the Logistic Regression model
lr_model = LogisticRegression(max_iter=1000)

# Train the model
lr_model.fit(X_train_tfidf, y_train)

# Make predictions on the testing data
lr_predictions = lr_model.predict(X_test_tfidf)

# Calculate accuracy
lr_accuracy = accuracy_score(y_test, lr_predictions)

# Display results
print("\nLogistic Regression Results:")
print("Accuracy:", lr_accuracy)

print("\nFirst 10 predictions:")
print(lr_predictions[:10])

print("\nFirst 10 actual labels:")
print(y_test.iloc[:10].tolist())


from sklearn.metrics import precision_score, recall_score, confusion_matrix

# Function to evaluate a model
def evaluate_model(name, y_true, y_pred):

    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)

    # Get confusion matrix values
    tn, fp, fn, tp = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    ).ravel()

    # Calculate false positive and false negative rates
    fpr = fp / (fp + tn)
    fnr = fn / (fn + tp)

    # Display results
    print("\n" + name)
    print("Accuracy:", accuracy)
    print("Precision:", precision)
    print("Recall:", recall)
    print("False Positive Rate:", fpr)
    print("False Negative Rate:", fnr)

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_true, y_pred, labels=[0, 1]))


# Evaluate Naive Bayes
evaluate_model("Naive Bayes", y_test, nb_predictions)

# Evaluate Logistic Regression
evaluate_model("Logistic Regression", y_test, lr_predictions)


import matplotlib.pyplot as plt
import numpy as np

# Calculate metrics for each model
def get_metrics(y_true, y_pred):

    tn, fp, fn, tp = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    ).ravel()

    return [
        accuracy_score(y_true, y_pred),
        precision_score(y_true, y_pred),
        recall_score(y_true, y_pred),
        fp / (fp + tn),
        fn / (fn + tp)
    ]


# Store the results for both models
nb_metrics = get_metrics(y_test, nb_predictions)
lr_metrics = get_metrics(y_test, lr_predictions)

# Names of the evaluation metrics
metrics = ["Accuracy", "Precision", "Recall", "FPR", "FNR"]

# Set up bar positions
x = np.arange(len(metrics))
width = 0.35

# Create the graph
plt.figure(figsize=(10, 6))

plt.bar(x - width / 2, nb_metrics, width, label="Naive Bayes")
plt.bar(x + width / 2, lr_metrics, width, label="Logistic Regression")

# Add labels and title
plt.xticks(x, metrics)
plt.ylabel("Score")
plt.title("Baseline Model Performance")
plt.ylim(0, 1.05)
plt.legend()

# Save the graph
plt.tight_layout()
plt.savefig(RESULTS / "baseline_comparison.png", dpi=300)
plt.close()

print("\nGraph saved as baseline_comparison.png")


import joblib
from sklearn.pipeline import Pipeline

# Combine TF-IDF and Naive Bayes
nb_pipeline = Pipeline([
    ("tfidf", vectorizer),
    ("classifier", nb_model)
])

# Combine TF-IDF and Logistic Regression
lr_pipeline = Pipeline([
    ("tfidf", vectorizer),
    ("classifier", lr_model)
])

# Save both trained pipelines
joblib.dump(nb_pipeline, SAVED_MODELS / "naive_bayes.joblib")
joblib.dump(lr_pipeline, SAVED_MODELS / "logistic_regression.joblib")

# Save the original testing data
test_data = pd.DataFrame({
    "text": X_test,
    "label": y_test
})

test_data.to_csv(DATA / "test_data.csv", index=False)

# Verify that the saved models work
loaded_nb = joblib.load(SAVED_MODELS / "naive_bayes.joblib")
loaded_lr = joblib.load(SAVED_MODELS / "logistic_regression.joblib")

assert np.array_equal(
    loaded_nb.predict(X_test), nb_predictions
)

assert np.array_equal(
    loaded_lr.predict(X_test), lr_predictions
)

print("\nBoth models saved successfully.")
print("Testing data saved successfully.")
print("Saved model predictions verified.")









