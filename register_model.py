import sys
from pathlib import Path

import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from fraudguard_datagen import generate_transactions

MODEL_FEATURES = [
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest"
]

RANDOM_SEED = 42

mlflow.set_tracking_uri((PROJECT_ROOT / "mlruns").as_uri())
mlflow.set_experiment("fraudguard-baseline")

df = generate_transactions(
    n_rows=200_000,
    fraud_rate=0.006,
    missing_rate=0.001,
    seed=RANDOM_SEED
)

model_df = df.dropna(subset=MODEL_FEATURES).copy()
X = model_df[MODEL_FEATURES]
y = model_df["isFraud"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=RANDOM_SEED,
    stratify=y
)

with mlflow.start_run(run_name="fraudguard-baseline-retrain"):
    clf = RandomForestClassifier(
        n_estimators=100,
        random_state=RANDOM_SEED
    )

    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    y_proba = clf.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, y_pred)
    test_auc = roc_auc_score(y_test, y_proba)
    test_recall = recall_score(y_test, y_pred, zero_division=0)
    test_precision = precision_score(y_test, y_pred, zero_division=0)

    mlflow.log_params({
        "model_type": "RandomForestClassifier",
        "n_estimators": 100,
        "random_state": RANDOM_SEED
    })

    mlflow.log_metrics({
        "accuracy": accuracy,
        "test_auc": test_auc,
        "test_recall": test_recall,
        "test_precision": test_precision
    })

    mlflow.sklearn.log_model(
        clf,
        artifact_path="model",
        registered_model_name="fraudguard-baseline",
        skops_trusted_types=["sklearn.tree._tree.Tree"]
    )

client = mlflow.tracking.MlflowClient()

latest_versions = client.get_latest_versions(
    "fraudguard-baseline",
    stages=["None"]
)

latest_version = latest_versions[0]

client.transition_model_version_stage(
    name="fraudguard-baseline",
    version=latest_version.version,
    stage="Staging"
)

print(
    f"Registered fraudguard-baseline v{latest_version.version}, "
    "transitioned to Staging."
)
