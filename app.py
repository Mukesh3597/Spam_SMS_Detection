import pickle

model = pickle.load(open("model/spam_model.pkl", "rb"))
vectorizer = pickle.load(open("model/vectorizer.pkl", "rb"))

message = input("Enter Message : ")

message_data = vectorizer.transform([message])

prediction = model.predict(message_data)

if prediction[0] == 1:
    print("\nSpam Message")
else:
    print("\nNormal Message")