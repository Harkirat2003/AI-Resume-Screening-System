import os
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "AI_Resume_Screening.csv")
MODEL_DIR = os.path.join(BASE_DIR, "models")
MODEL_PATH = os.path.join(MODEL_DIR, "resume_model.pkl")

TARGET = "Recruiter Decision"
DROP_COLUMNS = ["Resume_ID", "Name", TARGET]


def main():
    os.makedirs(MODEL_DIR, exist_ok=True)
    df = pd.read_csv(DATA_PATH)
    df = df.dropna(subset=[TARGET])

    # Convert dataset labels into final app labels.
    y = df[TARGET].map({"Hire": "Selected", "Reject": "Rejected"})
    X = df.drop(columns=DROP_COLUMNS)

    categorical_cols = X.select_dtypes(include=["object"]).columns.tolist()
    numeric_cols = X.select_dtypes(exclude=["object"]).columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
            ("num", StandardScaler(), numeric_cols),
        ]
    )

    model = RandomForestClassifier(
        n_estimators=250,
        random_state=42,
        class_weight="balanced",
        max_depth=None,
    )

    pipeline = Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    pipeline.fit(X_train, y_train)
    preds = pipeline.predict(X_test)

    joblib.dump({
        "pipeline": pipeline,
        "features": X.columns.tolist(),
        "categorical_cols": categorical_cols,
        "numeric_cols": numeric_cols,
        "classes": list(pipeline.classes_),
    }, MODEL_PATH)

    print("Model saved:", MODEL_PATH)
    print("Accuracy:", round(accuracy_score(y_test, preds) * 100, 2), "%")
    print("Confusion Matrix:\n", confusion_matrix(y_test, preds))
    print("Classification Report:\n", classification_report(y_test, preds))


if __name__ == "__main__":
    main()
