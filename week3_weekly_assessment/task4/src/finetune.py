from pathlib import Path
import pandas as pd
import torch

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "training_data.csv"
MODEL_DIR = BASE_DIR / "models" / "fine_tuned_model"
REPORT_DIR = BASE_DIR / "reports"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

# Load dataset
df = pd.read_csv(DATA_PATH)

labels = {
    "billing": 0,
    "delivery": 1,
    "technical": 2
}

df["label_id"] = df["label"].map(labels)

texts = df["text"].astype(str).tolist()
targets = df["label_id"].tolist()

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    texts,
    targets,
    test_size=0.2,
    random_state=42,
    stratify=targets
)

# Load pretrained model
MODEL_NAME = "distilbert-base-uncased"

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

print("Loading DistilBERT...")
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=3
)

# Tokenize data
train_tokens = tokenizer(
    X_train,
    padding=True,
    truncation=True,
    max_length=128,
    return_tensors="pt"
)

test_tokens = tokenizer(
    X_test,
    padding=True,
    truncation=True,
    max_length=128,
    return_tensors="pt"
)

train_labels = torch.tensor(y_train)
test_labels = torch.tensor(y_test)

# Training setup
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=2e-5
)

epochs = 3

print("\nStarting fine-tuning...")

for epoch in range(epochs):
    model.train()
    optimizer.zero_grad()

    outputs = model(
        **train_tokens,
        labels=train_labels
    )

    loss = outputs.loss
    loss.backward()
    optimizer.step()

    print(
        f"Epoch {epoch + 1}/{epochs}, "
        f"Loss: {loss.item():.4f}"
    )

# Evaluation
model.eval()

with torch.no_grad():
    outputs = model(**test_tokens)
    predictions = torch.argmax(outputs.logits, dim=1)

accuracy = accuracy_score(
    y_test,
    predictions.numpy()
)

print("\nFine-tuned model accuracy:", round(accuracy, 4))

# Save model and tokenizer
model.save_pretrained(MODEL_DIR)
tokenizer.save_pretrained(MODEL_DIR)

# Save label mapping
with open(MODEL_DIR / "labels.txt", "w") as file:
    file.write("0=billing\n1=delivery\n2=technical\n")

# Save report
with open(REPORT_DIR / "finetune_results.txt", "w") as file:
    file.write(f"Fine-tuned DistilBERT accuracy: {accuracy:.4f}\n")
    file.write(f"Epochs: {epochs}\n")

print("\nModel saved successfully!")
print("Fine-tuning completed!")