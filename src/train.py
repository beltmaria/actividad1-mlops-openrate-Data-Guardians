import json
from pathlib import Path
 
import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
 
 
def load_params():
    with open("params.yaml", "r", encoding="utf-8") as file:
        return yaml.safe_load(file)
 
 
def load_data(path: str) -> pd.DataFrame:
    return pd.read_csv(path)
 
 
def build_preprocessor(X: pd.DataFrame):
    categorical_features = X.select_dtypes(include=["object"]).columns.tolist()
    numeric_features = X.select_dtypes(exclude=["object"]).columns.tolist()
 
    preprocessor = ColumnTransformer(
        transformers=[
            ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_features),
            ("numeric", StandardScaler(), numeric_features),
        ]
    )
 
    return preprocessor
 
 
def evaluate_model(model, X_test, y_test):
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]
 
    metrics = {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions, zero_division=0),
        "recall": recall_score(y_test, predictions, zero_division=0),
        "f1_score": f1_score(y_test, predictions, zero_division=0),
        "roc_auc": roc_auc_score(y_test, probabilities),
    }
 
    return metrics
 
 
def train_and_log_model(model_name, model, preprocessor, X_train, X_test, y_train, y_test):
    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model),
        ]
    )
 
    with mlflow.start_run(run_name=model_name):
        pipeline.fit(X_train, y_train)
 
        metrics = evaluate_model(pipeline, X_test, y_test)
 
        mlflow.log_param("model_name", model_name)
 
        for metric_name, metric_value in metrics.items():
            mlflow.log_metric(metric_name, metric_value)
 
        mlflow.sklearn.log_model(pipeline, artifact_path=model_name)
 
    return pipeline, metrics
 
 
def main():
    params = load_params()
 
    data_path = "data/raw/openrate_mock.csv"
    data = load_data(data_path)
 
    X = data.drop(columns=["target_opened", "user_id"])
    y = data["target_opened"]
 
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=params["split"]["test_size"],
        random_state=params["split"]["random_state"],
        stratify=y,
    )
 
    preprocessor = build_preprocessor(X)
 
    models = {
        "logistic_regression": LogisticRegression(
            max_iter=params["models"]["logistic_regression"]["max_iter"]
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=params["models"]["random_forest"]["n_estimators"],
            max_depth=params["models"]["random_forest"]["max_depth"],
            random_state=params["models"]["random_forest"]["random_state"],
        ),
    }
 
    mlflow.set_experiment("openrate_classification")
 
    results = {}
    trained_models = {}
 
    for model_name, model in models.items():
        trained_model, metrics = train_and_log_model(
            model_name,
            model,
            preprocessor,
            X_train,
            X_test,
            y_train,
            y_test,
        )
 
        results[model_name] = metrics
        trained_models[model_name] = trained_model
 
    primary_metric = params["metrics"]["primary_metric"]
 
    best_model_name = max(
        results,
        key=lambda model_name: results[model_name][primary_metric],
    )
 
    best_model = trained_models[best_model_name]
 
    Path("models").mkdir(parents=True, exist_ok=True)
    Path("outputs").mkdir(parents=True, exist_ok=True)
 
    joblib.dump(best_model, "models/best_model.joblib")
 
    final_results = {
        "best_model": best_model_name,
        "primary_metric": primary_metric,
        "metrics": results,
    }
 
    with open("outputs/metrics.json", "w", encoding="utf-8") as file:
        json.dump(final_results, file, indent=4)
 
    comparison_table = pd.DataFrame(results).T
    comparison_table.to_csv("outputs/model_comparison.csv")
 
    print("Entrenamiento finalizado correctamente.")
    print(f"Mejor modelo: {best_model_name}")
    print(f"Métrica principal: {primary_metric}")
    print("Resultados guardados en outputs/metrics.json")
    print("Modelo guardado en models/best_model.joblib")
 
 
if __name__ == "__main__":
    main()