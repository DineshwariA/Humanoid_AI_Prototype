import re
import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    train_test_split,
    GridSearchCV,
    StratifiedKFold
)
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support
)

warnings.filterwarnings("ignore")

# ------------------------------------------------------------
# PATHS AND SETTINGS
# ------------------------------------------------------------

PROJECT_FOLDER = Path(__file__).resolve().parents[1]
DATASET_PATH = PROJECT_FOLDER / "data" / "intent_dataset.csv"
MODEL_FOLDER = PROJECT_FOLDER / "models"
MODEL_FOLDER.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_FOLDER / "sklearn_intent_model.pkl"
METADATA_PATH = MODEL_FOLDER / "sklearn_intent_metadata.json"

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5
CONFIDENCE_THRESHOLD = 0.45

EXPECTED_INTENTS = [
    "greeting",
    "status_request",
    "stop_request",
    "task_information",
    "vision_request",
    "battery_request",
    "project_information"
]


# ------------------------------------------------------------
# TEXT CLEANING
# ------------------------------------------------------------

def normalize_text(text):
    text = str(text).lower().strip()
    text = re.sub(r"[^a-z0-9\s']", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text


# ------------------------------------------------------------
# LOAD AND VALIDATE DATASET
# ------------------------------------------------------------

if not DATASET_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATASET_PATH}\n"
        "Create data/intent_dataset.csv before training."
    )

df = pd.read_csv(DATASET_PATH)

required_columns = {"text", "intent"}
if not required_columns.issubset(df.columns):
    raise ValueError("CSV must contain exactly these required columns: text, intent")

df = df[["text", "intent"]].dropna()
df["text"] = df["text"].astype(str).map(normalize_text)
df["intent"] = df["intent"].astype(str).str.strip()

df = df[df["text"] != ""]
df = df.drop_duplicates(subset=["text", "intent"])

# A single sentence should not have conflicting labels.
conflicts = df.groupby("text")["intent"].nunique()
conflicts = conflicts[conflicts > 1]
if not conflicts.empty:
    raise ValueError(
        "Some identical sentences have different intent labels. "
        f"Resolve these examples first: {conflicts.index.tolist()[:10]}"
    )

df = df.drop_duplicates(subset=["text"])
available_intents = sorted(df["intent"].unique())

missing = sorted(set(EXPECTED_INTENTS) - set(available_intents))
unexpected = sorted(set(available_intents) - set(EXPECTED_INTENTS))

if missing:
    raise ValueError(f"Missing intent classes: {missing}")
if unexpected:
    raise ValueError(f"Unexpected intent classes: {unexpected}")

counts = df["intent"].value_counts()
if counts.min() < CV_FOLDS:
    raise ValueError(
        f"Each intent needs at least {CV_FOLDS} examples. "
        f"Current counts: {counts.to_dict()}"
    )

X = df["text"].to_numpy()
y = df["intent"].to_numpy()

print("\nDATASET SUMMARY")
print("=" * 60)
print("Total unique examples:", len(df))
print("Number of intents:", len(available_intents))
print("\nExamples per intent:")
print(counts.to_string())


# ------------------------------------------------------------
# TRAIN / TEST SPLIT
# ------------------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y
)


# ------------------------------------------------------------
# WORD + CHARACTER TF-IDF FEATURES
# ------------------------------------------------------------

features = FeatureUnion([
    (
        "word",
        TfidfVectorizer(
            analyzer="word",
            ngram_range=(1, 3),
            min_df=1,
            max_features=30000,
            sublinear_tf=True,
            strip_accents="unicode"
        )
    ),
    (
        "character",
        TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(2, 5),
            min_df=1,
            max_features=40000,
            sublinear_tf=True
        )
    )
])


# ------------------------------------------------------------
# MODEL + HYPERPARAMETER TUNING
# ------------------------------------------------------------

pipeline = Pipeline([
    ("features", features),
    (
        "classifier",
        LogisticRegression(
            max_iter=4000,
            class_weight="balanced",
            random_state=RANDOM_STATE
        )
    )
])

cv = StratifiedKFold(
    n_splits=CV_FOLDS,
    shuffle=True,
    random_state=RANDOM_STATE
)

parameter_grid = {
    "classifier__C": [0.1, 0.3, 0.5, 1, 2, 5, 10]
}

print("\nTRAINING AND HYPERPARAMETER SEARCH")
print("=" * 60)

search = GridSearchCV(
    estimator=pipeline,
    param_grid=parameter_grid,
    scoring="f1_macro",
    cv=cv,
    n_jobs=1,
    verbose=1,
    refit=True
)

search.fit(X_train, y_train)
best_model = search.best_estimator_

print("\nBEST PARAMETERS:", search.best_params_)
print("Best training CV macro-F1:", round(search.best_score_, 4))


# ------------------------------------------------------------
# HELD-OUT TEST EVALUATION
# ------------------------------------------------------------

test_predictions = best_model.predict(X_test)

test_accuracy = accuracy_score(y_test, test_predictions)
precision, recall, f1, _ = precision_recall_fscore_support(
    y_test,
    test_predictions,
    average="macro",
    zero_division=0
)

print("\nHELD-OUT TEST RESULTS")
print("=" * 60)
print(f"Accuracy:  {test_accuracy * 100:.2f}%")
print(f"Precision: {precision * 100:.2f}%")
print(f"Recall:    {recall * 100:.2f}%")
print(f"Macro F1:  {f1 * 100:.2f}%")

print("\nCLASSIFICATION REPORT")
print(classification_report(
    y_test,
    test_predictions,
    labels=available_intents,
    zero_division=0
))

print("\nCONFUSION MATRIX")
print("Intent order:", available_intents)
print(confusion_matrix(
    y_test,
    test_predictions,
    labels=available_intents
))


# ------------------------------------------------------------
# REFIT ON ALL AVAILABLE LABELLED DATA AND SAVE
# ------------------------------------------------------------

best_model.fit(X, y)
joblib.dump(best_model, MODEL_PATH)

metadata = {
    "model_name": "Logistic Regression",
    "intents": available_intents,
    "training_samples": int(len(df)),
    "examples_per_intent": {
        str(k): int(v) for k, v in counts.to_dict().items()
    },
    "best_parameters": search.best_params_,
    "training_cv_macro_f1": float(search.best_score_),
    "held_out_test_accuracy": float(test_accuracy),
    "held_out_test_macro_precision": float(precision),
    "held_out_test_macro_recall": float(recall),
    "held_out_test_macro_f1": float(f1),
    "confidence_threshold": CONFIDENCE_THRESHOLD,
    "note": (
        "Confidence is a model probability estimate, not a guarantee. "
        "Test performance may be optimistic if similar sentence patterns "
        "appear in both training and test sets."
    )
}

with METADATA_PATH.open("w", encoding="utf-8") as f:
    json.dump(metadata, f, indent=4)

print("\nMODEL SAVED")
print("Model:", MODEL_PATH)
print("Metadata:", METADATA_PATH)


# ------------------------------------------------------------
# PREDICTION FUNCTION
# ------------------------------------------------------------

def predict_intent(text):
    cleaned = normalize_text(text)

    if not cleaned:
        return {
            "command": text,
            "predicted_intent": "unknown",
            "confidence": 0.0,
            "needs_review": True,
            "top_predictions": []
        }

    probabilities = best_model.predict_proba([cleaned])[0]
    order = np.argsort(probabilities)[::-1]

    top_predictions = [
        {
            "intent": str(best_model.classes_[i]),
            "confidence": round(float(probabilities[i]), 4)
        }
        for i in order[:3]
    ]

    best_index = int(order[0])
    confidence = float(probabilities[best_index])

    return {
        "command": text,
        "predicted_intent": str(best_model.classes_[best_index]),
        "confidence": round(confidence, 4),
        "needs_review": confidence < CONFIDENCE_THRESHOLD,
        "top_predictions": top_predictions
    }


def predict_multiple(commands):
    return [predict_intent(command) for command in commands]


# ------------------------------------------------------------
# INTERACTIVE TESTING
# ------------------------------------------------------------

if __name__ == "__main__":
    print("\nSCIKIT-LEARN INTENT CLASSIFICATION")
    print("=" * 60)
    print("Model: Logistic Regression")
    print("Enter 'exit' to stop.")

    while True:
        user_input = input("\nEnter a command: ").strip()

        if user_input.lower() == "exit":
            print("Testing completed.")
            break

        if not user_input:
            print("Please enter a command.")
            continue

        result = predict_intent(user_input)

        print("\nPREDICTION")
        print("-" * 50)
        print("Command:", result["command"])
        print("Intent:", result["predicted_intent"])
        print("Confidence:", result["confidence"])
        print("Needs review:", result["needs_review"])

        print("\nTOP 3 PREDICTIONS")
        for item in result["top_predictions"]:
            print(item["intent"], ":", item["confidence"])

        if result["needs_review"]:
            print("Low confidence. Manual review is recommended.")
