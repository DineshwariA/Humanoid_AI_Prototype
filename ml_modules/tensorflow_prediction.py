import numpy as np
import tensorflow as tf

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report

import joblib


# ==========================================
# CONFIGURATION
# ==========================================

np.random.seed(42)
tf.random.set_seed(42)

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"

MODEL_DIR.mkdir(exist_ok=True)


# ==========================================
# GENERATE SIMULATED DATA
# ==========================================

def generate_dataset(samples=3000):

    battery = np.random.uniform(0, 100, samples)
    temperature = np.random.uniform(20, 100, samples)
    cpu_usage = np.random.uniform(0, 100, samples)
    memory_usage = np.random.uniform(0, 100, samples)

    X = np.column_stack((
        battery,
        temperature,
        cpu_usage,
        memory_usage
    ))

    y = []

    for i in range(samples):

        if temperature[i] > 75 or battery[i] < 15:
            y.append(2)

        elif temperature[i] > 60 or battery[i] < 35:
            y.append(1)

        else:
            y.append(0)

    return X, np.array(y)


X, y = generate_dataset()

print("Dataset generated:", len(X))


# ==========================================
# PREPROCESSING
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


# ==========================================
# BUILD TENSORFLOW MODEL
# ==========================================

model = tf.keras.Sequential([

    tf.keras.layers.Input(shape=(4,)),

    tf.keras.layers.Dense(32, activation="relu"),

    tf.keras.layers.Dense(16, activation="relu"),

    tf.keras.layers.Dense(3, activation="softmax")

])


# ==========================================
# COMPILE MODEL
# ==========================================

model.compile(

    optimizer="adam",

    loss="sparse_categorical_crossentropy",

    metrics=["accuracy"]

)


# ==========================================
# TRAIN MODEL
# ==========================================

print("\nTraining TensorFlow model...\n")

history = model.fit(

    X_train,

    y_train,

    epochs=50,

    batch_size=32,

    validation_split=0.2,

    verbose=1

)


# ==========================================
# EVALUATION
# ==========================================

loss, accuracy = model.evaluate(
    X_test,
    y_test,
    verbose=0
)

predictions = model.predict(
    X_test,
    verbose=0
)

predicted_labels = np.argmax(
    predictions,
    axis=1
)

print("\n================================")
print("MODEL EVALUATION")
print("================================")

print(f"Accuracy: {accuracy * 100:.2f}%")

print("\nClassification Report:")

print(

    classification_report(

        y_test,

        predicted_labels,

        target_names=[
            "Normal",
            "Warning",
            "Critical"
        ],

        zero_division=0

    )

)


# ==========================================
# SAVE MODEL
# ==========================================

model.save(
    MODEL_DIR / "tensorflow_sensor_model.keras"
)

joblib.dump(
    scaler,
    MODEL_DIR / "tensorflow_sensor_scaler.pkl"
)

print("\nTensorFlow model saved successfully!")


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

    probabilities = model.predict(
        scaled_data,
        verbose=0
    )

    prediction = np.argmax(
        probabilities,
        axis=1
    )[0]

    labels = [
        "Normal",
        "Warning",
        "Critical"
    ]

    return {

        "condition": labels[prediction],

        "confidence": round(
            float(np.max(probabilities)),
            4
        )

    }


# ==========================================
# TEST PREDICTION
# ==========================================

result = predict_condition(

    battery=85,

    temperature=35,

    cpu_usage=40,

    memory_usage=50

)

print("\nSample Prediction:")
print(result)