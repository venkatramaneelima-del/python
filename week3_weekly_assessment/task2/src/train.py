# ==========================================
# WEEK 3 - TASK 2
# PYTORCH TRAINING PIPELINE
# ==========================================

import copy
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn

from torch.utils.data import Dataset, DataLoader

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

import joblib


# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"

DATA_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

CSV_PATH = DATA_DIR / "breast_cancer.csv"
MODEL_PATH = MODEL_DIR / "best_model.pth"
SCALER_PATH = MODEL_DIR / "scaler.pkl"

print("TASK 2 STARTED")
print("Project directory:", BASE_DIR)


# ==========================================
# 2. LOAD AND SAVE DATASET
# ==========================================

print("\nLoading Breast Cancer dataset...")

cancer = load_breast_cancer()

df = pd.DataFrame(
    cancer.data,
    columns=cancer.feature_names
)

df["target"] = cancer.target

df.to_csv(CSV_PATH, index=False)

print("Dataset created successfully!")
print("Dataset shape:", df.shape)

print("\nFirst five rows:")
print(df.head())

print("\nTarget distribution:")
print(df["target"].value_counts())


# ==========================================
# 3. CUSTOM CSV DATASET
# ==========================================

class CsvDataset(Dataset):

    def __init__(self, X, y):

        self.X = torch.tensor(
            X,
            dtype=torch.float32
        )

        self.y = torch.tensor(
            y,
            dtype=torch.long
        )

    def __len__(self):
        return len(self.y)

    def __getitem__(self, index):

        return self.X[index], self.y[index]


# ==========================================
# 4. LOAD FEATURES AND TARGET
# ==========================================

df = pd.read_csv(CSV_PATH)

X = df.drop("target", axis=1).values
y = df["target"].values

print("\nFeatures shape:", X.shape)
print("Target shape:", y.shape)


# ==========================================
# 5. TRAIN VALIDATION SPLIT
# ==========================================

X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining samples:", len(X_train))
print("Validation samples:", len(X_val))


# ==========================================
# 6. FEATURE SCALING
# ==========================================

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)

X_val = scaler.transform(X_val)

joblib.dump(scaler, SCALER_PATH)

print("\nFeature scaling completed!")


# ==========================================
# 7. CREATE DATASETS
# ==========================================

train_dataset = CsvDataset(X_train, y_train)

val_dataset = CsvDataset(X_val, y_val)

print("Training dataset:", len(train_dataset))
print("Validation dataset:", len(val_dataset))


# ==========================================
# 8. CREATE DATALOADERS
# ==========================================

train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=32,
    shuffle=False
)

print("\nTraining batches:", len(train_loader))
print("Validation batches:", len(val_loader))


# ==========================================
# 9. BUILD PYTORCH MLP MODEL
# ==========================================

class MLP(nn.Module):

    def __init__(self):

        super().__init__()

        self.network = nn.Sequential(

            nn.Linear(30, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(32, 2)

        )

    def forward(self, x):

        return self.network(x)


# ==========================================
# 10. INITIALIZE MODEL
# ==========================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

model = MLP().to(device)

print("\nUsing device:", device)

total_parameters = sum(
    p.numel() for p in model.parameters()
)

print("Total parameters:", total_parameters)


# ==========================================
# 11. LOSS AND OPTIMIZER
# ==========================================

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)

epochs = 40
patience = 8

best_accuracy = 0.0
best_epoch = 0
epochs_without_improvement = 0

train_losses = []
val_accuracies = []


# ==========================================
# 12. TRAINING LOOP
# ==========================================

print("\nStarting model training...")

for epoch in range(epochs):

    model.train()

    running_loss = 0.0

    for features, labels in train_loader:

        features = features.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(features)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

    average_loss = running_loss / len(train_loader)

    train_losses.append(average_loss)


    # ======================================
    # VALIDATION
    # ======================================

    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():

        for features, labels in val_loader:

            features = features.to(device)
            labels = labels.to(device)

            outputs = model(features)

            predictions = torch.argmax(
                outputs, dim=1
            )

            correct += (
                predictions == labels
            ).sum().item()

            total += labels.size(0)

    val_accuracy = correct / total

    val_accuracies.append(val_accuracy)

    print(
        f"Epoch [{epoch + 1}/{epochs}] "
        f"Loss: {average_loss:.4f} "
        f"Validation Accuracy: {val_accuracy:.4f}"
    )


    # ======================================
    # EARLY STOPPING AND MODEL SAVING
    # ======================================

    if val_accuracy > best_accuracy:

        best_accuracy = val_accuracy

        best_epoch = epoch + 1

        best_state = copy.deepcopy(
            model.state_dict()
        )

        torch.save(
            best_state,
            MODEL_PATH
        )

        epochs_without_improvement = 0

    else:

        epochs_without_improvement += 1

    if epochs_without_improvement >= patience:

        print("\nEarly stopping activated!")

        break


# ==========================================
# 13. SAVE TRAINING LOSS GRAPH
# ==========================================

plt.figure(figsize=(8, 5))

plt.plot(train_losses, label="Training Loss")

plt.xlabel("Epoch")
plt.ylabel("Loss")

plt.title("PyTorch Training Loss")

plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "training_loss.png"
)

plt.close()

print("\nTraining loss graph saved!")


# ==========================================
# 14. LOAD SAVED MODEL
# ==========================================

print("\nLoading saved model...")

loaded_model = MLP().to(device)

loaded_state = torch.load(
    MODEL_PATH,
    map_location=device,
    weights_only=True
)

loaded_model.load_state_dict(loaded_state)

loaded_model.eval()

print("Model loaded successfully!")


# ==========================================
# 15. EVALUATE RELOADED MODEL
# ==========================================

correct = 0
total = 0

with torch.no_grad():

    for features, labels in val_loader:

        features = features.to(device)
        labels = labels.to(device)

        outputs = loaded_model(features)

        predictions = torch.argmax(
            outputs, dim=1
        )

        correct += (
            predictions == labels
        ).sum().item()

        total += labels.size(0)

reloaded_accuracy = correct / total

print("\nMODEL EVALUATION")

print(
    "Best validation accuracy:",
    round(best_accuracy, 4)
)

print("Best epoch:", best_epoch)

print(
    "Reloaded model accuracy:",
    round(reloaded_accuracy, 4)
)

print(
    "Accuracy identical:",
    np.isclose(best_accuracy, reloaded_accuracy)
)


# ==========================================
# 16. LOGISTIC REGRESSION COMPARISON
# ==========================================

print("\nLogistic Regression Comparison")

logistic_model = LogisticRegression(
    max_iter=2000,
    random_state=42
)

logistic_model.fit(X_train, y_train)

logistic_predictions = logistic_model.predict(X_val)

logistic_accuracy = accuracy_score(
    y_val, logistic_predictions
)

logistic_f1 = f1_score(
    y_val, logistic_predictions,
    average="macro"
)

print(
    "Logistic Regression Accuracy:",
    round(logistic_accuracy, 4)
)

print(
    "Logistic Regression Macro F1:",
    round(logistic_f1, 4)
)

# PyTorch model macro F1

all_predictions = []
all_labels = []

loaded_model.eval()

with torch.no_grad():

    for features, labels in val_loader:

        features = features.to(device)

        outputs = loaded_model(features)

        predictions = torch.argmax(
            outputs, dim=1
        )

        all_predictions.extend(
            predictions.cpu().numpy()
        )

        all_labels.extend(
            labels.numpy()
        )

pytorch_f1 = f1_score(
    all_labels,
    all_predictions,
    average="macro"
)

print(
    "PyTorch Macro F1:",
    round(pytorch_f1, 4)
)


# ==========================================
# 17. CONFUSION MATRIX
# ==========================================

print("\nPyTorch Confusion Matrix:")

print(
    confusion_matrix(
        all_labels,
        all_predictions
    )
)


# ==========================================
# 18. FINAL RESULTS
# ==========================================

print("\n===================================")

print("TASK 2 COMPLETED SUCCESSFULLY")

print("===================================")

print("Total parameters:", total_parameters)

print("Best epoch:", best_epoch)

print("Best validation accuracy:", round(best_accuracy, 4))

print("Reloaded accuracy:", round(reloaded_accuracy, 4))

print("Logistic Regression accuracy:", round(logistic_accuracy, 4))

print("\nGenerated files:")

print("Dataset:", CSV_PATH)
print("Saved model:", MODEL_PATH)
print("Scaler:", SCALER_PATH)
print("Loss graph:", REPORT_DIR / "training_loss.png")

print("\nAll operations completed!")