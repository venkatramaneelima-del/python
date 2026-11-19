from pathlib import Path
import pandas as pd
import numpy as np
import torch

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments
)

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "tickets.csv"
MODEL_DIR = BASE_DIR / "models" / "distilbert"
REPORT_DIR = BASE_DIR / "reports"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

# Load dataset
df = pd.read_csv(DATA_PATH)

# Encode labels
label_encoder = LabelEncoder()
df["label_id"] = label_encoder.fit_transform(df["label"])

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    df["text"].tolist(),
    df["label_id"].tolist(),
    test_size=0.30,
    random_state=42,
    stratify=df["label_id"]
)

# Load DistilBERT tokenizer
MODEL_NAME = "distilbert-base-uncased"

print("Loading DistilBERT tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

# Tokenize text
train_encodings = tokenizer(
    X_train, truncation=True, padding=True, max_length=128
)

test_encodings = tokenizer(
    X_test, truncation=True, padding=True, max_length=128
)

# PyTorch dataset
class TicketDataset(torch.utils.data.Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        item = {
            key: torch.tensor(value[index])
            for key, value in self.encodings.items()
        }
        item["labels"] = torch.tensor(
            self.labels[index], dtype=torch.long
        )
        return item

train_dataset = TicketDataset(train_encodings, y_train)
test_dataset = TicketDataset(test_encodings, y_test)

# Load classification model
print("Loading DistilBERT model...")
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=len(label_encoder.classes_)
)

# Training settings
training_args = TrainingArguments(
    output_dir=str(BASE_DIR / "transformer_output"),
    num_train_epochs=3,
    per_device_train_batch_size=4,
    per_device_eval_batch_size=4,
    learning_rate=2e-5,
    logging_steps=1,
    report_to="none",
    save_strategy="no"
)

# Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset
)

# Train
print("\nStarting DistilBERT training...")
trainer.train()

# Predict
predictions = trainer.predict(test_dataset)
predicted_labels = np.argmax(
    predictions.predictions, axis=1
)

# Evaluate
accuracy = accuracy_score(y_test, predicted_labels)

print("\nDistilBERT Results")
print("Accuracy:", round(accuracy, 4))
print(
    classification_report(
        y_test,
        predicted_labels,
        target_names=label_encoder.classes_,
        zero_division=0
    )
)

# Save model and tokenizer
trainer.save_model(str(MODEL_DIR))
tokenizer.save_pretrained(str(MODEL_DIR))

# Save report
with open(
    REPORT_DIR / "distilbert_results.txt",
    "w",
    encoding="utf-8"
) as file:
    file.write(f"DistilBERT Accuracy: {accuracy:.4f}\n")
    file.write(
        classification_report(
            y_test,
            predicted_labels,
            target_names=label_encoder.classes_,
            zero_division=0
        )
    )

print("\nDistilBERT model saved successfully!")
print("Transformer training completed!")