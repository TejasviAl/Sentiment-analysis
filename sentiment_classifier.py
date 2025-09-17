import pandas as pd
import numpy as np
import re
import nltk
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from transformers import BertTokenizer, TFBertForSequenceClassification
from tensorflow.keras.optimizers import Adam

# Download NLTK stopwords
nltk.download("stopwords")
from nltk.corpus import stopwords


# 1. Load Dataset

data = pd.read_csv("sample_reviews.csv")

# Map sentiments to numbers
label_map = {"negative": 0, "neutral": 1, "positive": 2}
data["label"] = data["sentiment"].map(label_map)


# 2. Preprocessing

stop_words = set(stopwords.words("english"))

def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+|https\S+", "", text)  # remove links
    text = re.sub(r"[^a-z\s]", "", text)  # keep only letters
    tokens = [w for w in text.split() if w not in stop_words]
    return " ".join(tokens)

data["cleaned"] = data["review"].apply(clean_text)


# 3. Train-Test Split

X_train, X_test, y_train, y_test = train_test_split(
    data["cleaned"], data["label"], test_size=0.2, random_state=42
)


# 4. BERT Tokenizer

tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")

train_encodings = tokenizer(
    list(X_train), truncation=True, padding=True, max_length=64, return_tensors="tf"
)
test_encodings = tokenizer(
    list(X_test), truncation=True, padding=True, max_length=64, return_tensors="tf"
)


# 5. Build Model

model = TFBertForSequenceClassification.from_pretrained(
    "bert-base-uncased", num_labels=3
)

optimizer = Adam(learning_rate=5e-5)
model.compile(optimizer=optimizer, loss=model.compute_loss, metrics=["accuracy"])


# 6. Train Model

history = model.fit(
    x={"input_ids": train_encodings["input_ids"], "attention_mask": train_encodings["attention_mask"]},
    y=np.array(y_train),
    validation_split=0.1,
    epochs=2,
    batch_size=8,
    verbose=1,
)


# 7. Evaluate

preds = model.predict(
    {"input_ids": test_encodings["input_ids"], "attention_mask": test_encodings["attention_mask"]}
).logits

y_pred = np.argmax(preds, axis=1)

print("\n📊 Classification Report:")
print(classification_report(y_test, y_pred, target_names=label_map.keys()))


# 8. Test Custom Review

def predict_sentiment(text):
    cleaned = clean_text(text)
    inputs = tokenizer(cleaned, truncation=True, padding=True, max_length=64, return_tensors="tf")
    outputs = model.predict(inputs).logits
    pred_class = np.argmax(outputs, axis=1)[0]
    return list(label_map.keys())[list(label_map.values()).index(pred_class)]

print("\n🔍 Custom Prediction Example:")
print("Review: 'This phone is really good!' → Sentiment:", predict_sentiment("This phone is really good!"))
