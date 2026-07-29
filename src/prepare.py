from pathlib import Path

import pandas as pd
import yaml
from sklearn.model_selection import train_test_split


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PARAMS_PATH = PROJECT_ROOT / "params.yaml"
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "openrate_mock.csv"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

TRAIN_PATH = PROCESSED_DIR / "train.csv"
TEST_PATH = PROCESSED_DIR / "test.csv"


def load_params() -> dict:
    """Carga los parámetros del proyecto desde params.yaml."""
    with PARAMS_PATH.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def load_data(path: Path) -> pd.DataFrame:
    """Carga el conjunto de datos generado."""
    if not path.exists():
        raise FileNotFoundError(
            f"No se encontró el archivo de datos: {path}. "
            "Ejecuta primero src/make_dataset.py."
        )

    return pd.read_csv(path)


def validate_data(data: pd.DataFrame) -> None:
    """Valida que las columnas esenciales estén presentes."""
    required_columns = {"user_id", "target_opened"}
    missing_columns = required_columns.difference(data.columns)

    if missing_columns:
        raise ValueError(
            f"Faltan columnas obligatorias: {sorted(missing_columns)}"
        )

    if data.empty:
        raise ValueError("El conjunto de datos está vacío.")

    if data["target_opened"].isna().any():
        raise ValueError("La variable target_opened contiene valores faltantes.")

    invalid_targets = set(data["target_opened"].unique()).difference({0, 1})

    if invalid_targets:
        raise ValueError(
            f"target_opened contiene valores diferentes de 0 y 1: "
            f"{sorted(invalid_targets)}"
        )


def split_data(
    data: pd.DataFrame,
    test_size: float,
    random_state: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Divide los datos en entrenamiento y prueba."""
    train_data, test_data = train_test_split(
        data,
        test_size=test_size,
        random_state=random_state,
        stratify=data["target_opened"],
    )

    return train_data, test_data


def save_data(
    train_data: pd.DataFrame,
    test_data: pd.DataFrame,
) -> None:
    """Guarda los datos procesados."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    train_data.to_csv(TRAIN_PATH, index=False)
    test_data.to_csv(TEST_PATH, index=False)


def main() -> None:
    """Ejecuta la preparación de los datos."""
    params = load_params()
    data = load_data(RAW_DATA_PATH)

    validate_data(data)

    train_data, test_data = split_data(
        data=data,
        test_size=params["split"]["test_size"],
        random_state=params["split"]["random_state"],
    )

    save_data(train_data, test_data)

    print("Preparación de datos finalizada correctamente.")
    print(f"Registros de entrenamiento: {len(train_data)}")
    print(f"Registros de prueba: {len(test_data)}")
    print(f"Archivo generado: {TRAIN_PATH}")
    print(f"Archivo generado: {TEST_PATH}")


if __name__ == "__main__":
    main()