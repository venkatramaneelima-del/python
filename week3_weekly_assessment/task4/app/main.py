from pathlib import Path

import torch
from fastapi import FastAPI
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForSequenceClassification

app = FastAPI(
    title="Support Ticket Classifier",
    description="API for classifying support tickets",
    version="1.0"
)

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models" / "fine_tuned_model"

tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)

model.eval()

labels = {
    0: "billing",
    1: "delivery",
    2: "technical"
}


class Ticket(BaseModel):
    text: str


@app.get("/")
def home():
    return {"message": "Support Ticket Classifier API is running!"}


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/predict")
def predict(ticket: Ticket):
    inputs = tokenizer(
        ticket.text,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=128
    )

    with torch.no_grad():
        outputs = model(**inputs)

    prediction = torch.argmax(outputs.logits, dim=1).item()

    return {
        "ticket": ticket.text,
        "predicted_category": labels[prediction]
    }