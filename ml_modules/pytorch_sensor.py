import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import joblib

from pathlib import Path
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


# ==========================================
# CONFIGURATION
# ==========================================

torch.manual_seed(42)
np.random.seed(42)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Using device:", device)


# ==========================================
# SIMULATED SENSOR DATASET
# ==========================================

def generate_dataset(samples=10000):

    battery = np.random.uniform(0, 100, samples)
    temperature = np.random.uniform(20, 100, samples)
    cpu_usage = np.random.uniform(0, 100, samples)
    memory_usage = np.random.uniform(0, 100, samples)

    data = np.column_stack((
        battery,
        temperature,
        cpu_usage,
        memory_usage
    ))

    labels = np.zeros(samples, dtype=np.int64)

    critical = (
        (temperature >= 85) |
        (battery <= 10)
    )

    warning = (
        (temperature >= 75) |
        (battery <= 20)
    ) & ~critical

    labels[warning] = 1
    labels[critical] = 2

    return data, labels


X, y = generate_dataset()

print("\nDataset generated successfully!")
print("Total samples:", len(X))
print("Class distribution:", np.bincount(y))


# ==========================================
# DATA PREPROCESSING
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

X_train = torch.tensor(X_train, dtype=torch.float32)
X_test = torch.tensor(X_test, dtype=torch.float32)

y_train = torch.tensor(y_train, dtype=torch.long)
y_test = torch.tensor(y_test, dtype=torch.long)

train_dataset = TensorDataset(X_train, y_train)

train_loader = DataLoader(
    train_dataset,
    batch_size=64,
    shuffle=True
)

X_test = X_test.to(device)
y_test = y_test.to(device)


# ==========================================
# NEURAL NETWORK
# ==========================================

class SensorNetwork(nn.Module):

    def __init__(self):

        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(4, 64),
            nn.ReLU(),

            nn.Linear(64, 32),
            nn.ReLU(),

            nn.Linear(32, 16),
            nn.ReLU(),

            nn.Linear(16, 3)
        )

    def forward(self, x):
        return self.network(x)


model = SensorNetwork().to(device)


# ==========================================
# TRAINING
# ==========================================

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=0.001
)

scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="min",
    factor=0.5,
    patience=8
)

epochs = 100

print("\nTraining PyTorch neural network...\n")

for epoch in range(epochs):

    model.train()

    total_loss = 0

    for batch_X, batch_y in train_loader:

        batch_X = batch_X.to(device)
        batch_y = batch_y.to(device)

        outputs = model(batch_X)

        loss = criterion(outputs, batch_y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(batch_X)

    average_loss = total_loss / len(train_dataset)

    scheduler.step(average_loss)

    if (epoch + 1) % 10 == 0:

        print(
            f"Epoch [{epoch + 1}/{epochs}] "
            f"Loss: {average_loss:.4f}"
        )


# ==========================================
# MODEL EVALUATION
# ==========================================

model.eval()

with torch.no_grad():

    predictions = model(X_test)

    predicted_labels = torch.argmax(
        predictions,
        dim=1
    )

    actual = y_test.cpu().numpy()
    predicted = predicted_labels.cpu().numpy()

    accuracy = accuracy_score(actual, predicted)


print("\n================================")
print("MODEL EVALUATION")
print("================================")

print(f"Accuracy: {accuracy * 100:.2f}%")

print("\nClassification Report:")

print(
    classification_report(
        actual,
        predicted,
        labels=[0, 1, 2],
        target_names=[
            "Normal",
            "Warning",
            "Critical"
        ],
        zero_division=0
    )
)

print("\nConfusion Matrix:")

print(
    confusion_matrix(
        actual,
        predicted,
        labels=[0, 1, 2]
    )
)


# ==========================================
# SAVE MODEL AND PREPROCESSOR
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)

torch.save(
    model.state_dict(),
    MODEL_DIR / "pytorch_sensor_model.pth"
)

joblib.dump(
    scaler,
    MODEL_DIR / "pytorch_sensor_scaler.pkl"
)

print("\nModel and scaler saved successfully!")


# ==========================================
# PREDICTION FUNCTION
# ==========================================

def predict_condition(
    battery,
    temperature,
    cpu_usage,
    memory_usage
):

    sensor_data = np.array([[
        battery,
        temperature,
        cpu_usage,
        memory_usage
    ]])

    scaled_data = scaler.transform(sensor_data)

    input_tensor = torch.tensor(
        scaled_data,
        dtype=torch.float32
    ).to(device)

    model.eval()

    with torch.no_grad():

        output = model(input_tensor)

        probabilities = torch.softmax(output, dim=1)

        prediction = torch.argmax(
            probabilities,
            dim=1
        ).item()

        confidence = probabilities[0][prediction].item()

    labels = [
        "Normal",
        "Warning",
        "Critical"
    ]

    return {
        "condition": labels[prediction],
        "confidence": round(confidence, 4)
    }


# ==========================================
# TEST PREDICTIONS
# ==========================================

print("\n================================")
print("SENSOR PREDICTION TEST")
print("================================")

test_cases = [
    (83, 62, 40, 50),
    (18, 62, 40, 50),
    (83, 78, 40, 50),
    (8, 90, 70, 75)
]

for battery, temperature, cpu, memory in test_cases:

    result = predict_condition(
        battery,
        temperature,
        cpu,
        memory
    )

    print(
        f"\nBattery: {battery}% | "
        f"Temperature: {temperature}°C"
    )

    print("Prediction:", result)
