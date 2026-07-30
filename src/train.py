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
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[1]

PARAMS_PATH = PROJECT_ROOT / "params.yaml"
TRAIN_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "train.csv"
TEST_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "test.csv"

MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

BEST_MODEL_PATH = MODELS_DIR / "best_model.joblib"
METRICS_PATH = OUTPUTS_DIR / "metrics.json"
COMPARISON_PATH = OUTPUTS_DIR / "model_comparison.csv"


def load_params() -> dict:
    """Carga los parámetros definidos en params.yaml."""
    with PARAMS_PATH.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def load_data(path: Path) -> pd.DataFrame:
    """Carga un archivo CSV y verifica que exista."""
    if not path.exists():
        raise FileNotFoundError(
            f"No se encontró el archivo: {path}. "
            "Ejecuta primero la etapa de preparación de datos."
        )

    return pd.read_csv(path)


def separate_features_target(
    data: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series]:
    """Separa las variables predictoras y la variable objetivo."""
    required_columns = {"user_id", "target_opened"}
    missing_columns = required_columns.difference(data.columns)

    if missing_columns:
        raise ValueError(
            f"Faltan columnas obligatorias: {sorted(missing_columns)}"
        )

    features = data.drop(columns=["target_opened", "user_id"])
    target = data["target_opened"]

    return features, target


def build_preprocessor(features: pd.DataFrame) -> ColumnTransformer:
    """Construye el preprocesamiento de variables."""
    categorical_features = (
        features.select_dtypes(include=["object"]).columns.tolist()
    )

    numeric_features = (
        features.select_dtypes(exclude=["object"]).columns.tolist()
    )

    return ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_features,
            ),
            (
                "numeric",
                StandardScaler(),
                numeric_features,
            ),
        ]
    )


def evaluate_model(
    model: Pipeline,
    x_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict:
    """Calcula las métricas de evaluación del modelo."""
    predictions = model.predict(x_test)
    probabilities = model.predict_proba(x_test)[:, 1]

    return {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(
            y_test,
            predictions,
            zero_division=0,
        ),
        "recall": recall_score(
            y_test,
            predictions,
            zero_division=0,
        ),
        "f1_score": f1_score(
            y_test,
            predictions,
            zero_division=0,
        ),
        "roc_auc": roc_auc_score(y_test, probabilities),
    }


def train_and_log_model(
    model_name: str,
    model,
    preprocessor: ColumnTransformer,
    x_train: pd.DataFrame,
    x_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> tuple[Pipeline, dict]:
    """Entrena un modelo y registra sus resultados en MLflow."""
    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model),
        ]
    )

    with mlflow.start_run(run_name=model_name):
        pipeline.fit(x_train, y_train)

        metrics = evaluate_model(
            pipeline,
            x_test,
            y_test,
        )

        mlflow.log_param("model_name", model_name)

        for metric_name, metric_value in metrics.items():
            mlflow.log_metric(metric_name, metric_value)

        mlflow.sklearn.log_model(
            pipeline,
            artifact_path=model_name,
        )

    return pipeline, metrics


def main() -> None:
    """Ejecuta el entrenamiento, evaluación y selección del modelo."""
    params = load_params()

    train_data = load_data(TRAIN_DATA_PATH)
    test_data = load_data(TEST_DATA_PATH)

    x_train, y_train = separate_features_target(train_data)
    x_test, y_test = separate_features_target(test_data)

    preprocessor = build_preprocessor(x_train)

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

    # URI relativa para evitar rutas locales como D:/MAESTRIA/...
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("openrate_classification")

    results = {}
    trained_models = {}

    for model_name, model in models.items():
        trained_model, metrics = train_and_log_model(
            model_name=model_name,
            model=model,
            preprocessor=preprocessor,
            x_train=x_train,
            x_test=x_test,
            y_train=y_train,
            y_test=y_test,
        )

        results[model_name] = metrics
        trained_models[model_name] = trained_model

    primary_metric = params["metrics"]["primary_metric"]

    best_model_name = max(
        results,
        key=lambda name: results[name][primary_metric],
    )

    best_model = trained_models[best_model_name]

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(best_model, BEST_MODEL_PATH)

    final_results = {
        "best_model": best_model_name,
        "primary_metric": primary_metric,
        "metrics": results,
    }

    with METRICS_PATH.open("w", encoding="utf-8") as file:
        json.dump(final_results, file, indent=4)

    comparison_table = pd.DataFrame(results).T
    comparison_table.to_csv(COMPARISON_PATH)

    print("Entrenamiento finalizado correctamente.")
    print(f"Mejor modelo: {best_model_name}")
    print(f"Métrica principal: {primary_metric}")
    print(f"Resultados guardados en: {METRICS_PATH}")
    print(f"Comparación guardada en: {COMPARISON_PATH}")
    print(f"Modelo guardado en: {BEST_MODEL_PATH}")


if __name__ == "__main__":
    main()