import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

import joblib

# Load the dataset
df = pd.read_csv("dataset/spam.csv", encoding="latin-1")
# print(df.head())
# Keep only the first two columns
df = df[['v1', 'v2']]
df.columns = ['label', 'message']
# print(df.head())
# Convert labels into numbers
df['label'] = df['label'].map({'ham': 0, 'spam': 1})
# print(df.head())
# Features (Input)
X = df['message']

# Labels (Output)
y = df['label']
# Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)
# Convert text into numerical features
vectorizer = TfidfVectorizer()
# Learn from training data and convert it into numbers
X_train = vectorizer.fit_transform(X_train)

# Convert test data using the same learned vocabulary
X_test = vectorizer.transform(X_test)

# Create the model
model = MultinomialNB()

# Train the model
model.fit(X_train, y_train)
# Predict on test data
y_pred = model.predict(X_test)
# Calculate model accuracy
accuracy = accuracy_score(y_test, y_pred)

# Print the accuracy
print(f"Model Accuracy: {accuracy * 100:.2f}%")

# Save the trained model
joblib.dump(model, "models/spam_model.pkl")

# Save the TF-IDF vectorizer
joblib.dump(vectorizer, "models/vectorizer.pkl")

print("Model and Vectorizer saved successfully!")