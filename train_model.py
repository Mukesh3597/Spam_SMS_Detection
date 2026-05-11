import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report


df = pd.read_csv("dataset/train.csv")

x = df['sms']
y = df['label']

vectorizer = TfidfVectorizer()

x = vectorizer.fit_transform(x)
x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=0.2,
    random_state=42
)

model = MultinomialNB()

model.fit(x_train, y_train)
y_pred = model.predict(x_test)
accuracy = accuracy_score(y_test, y_pred)

print("Accuracy :", accuracy)

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))
pickle.dump(model, open("model/spam_model.pkl", "wb"))

pickle.dump(vectorizer, open("model/vectorizer.pkl", "wb"))

print("\nModel Saved Successfully!")