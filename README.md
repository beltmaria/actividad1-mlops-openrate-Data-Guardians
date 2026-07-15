# Actividad Integradora 1 - MLOps Open Rate

## Descripción del proyecto

Este repositorio contiene el desarrollo de un mini flujo MLOps para la predicción de Open Rate, es decir, la probabilidad de que un usuario abra una notificación push.

El objetivo principal del proyecto es construir un flujo reproducible, trazable y documentado, integrando herramientas como GitHub, Poetry, DVC y MLflow. El proyecto incluye la generación de un dataset mock, versionamiento de datos, entrenamiento de modelos de clasificación, seguimiento de experimentos y comparación de resultados.

## Problema de negocio

Una empresa de notificaciones digitales desea predecir si un usuario abrirá o no una notificación push. Para ello, se construyó un dataset simulado con variables relacionadas con el usuario, el tipo de campaña, el dispositivo, el horario de envío y el comportamiento histórico de apertura.

La variable objetivo del proyecto es:

```text
target_opened
```

Donde:

```text
1 = el usuario abrió la notificación
0 = el usuario no abrió la notificación
```

## Herramientas utilizadas

* Python
* Git y GitHub
* Poetry
* DVC
* MLflow
* Pandas
* Scikit-learn
* Joblib
* PyYAML

## Estructura del repositorio

```text
actividad1-mlops-openrate-Data-Guardians/
├── data/
│   └── raw/
├── src/
│   ├── make_dataset.py
│   └── train.py
├── models/
│   └── best_model.joblib
├── outputs/
│   ├── metrics.json
│   └── model_comparison.csv
├── notebooks/
├── mlruns/
├── .dvc/
├── .gitignore
├── .dvcignore
├── dvc.yaml
├── dvc.lock
├── params.yaml
├── pyproject.toml
├── poetry.lock
├── TEAM.md
└── README.md
```

## Dataset mock

El dataset simulado se construyó con variables sugeridas para un caso de predicción de apertura de notificaciones:

* `user_id`
* `site`
* `campaign_type`
* `device_os`
* `hour_of_day`
* `day_of_week`
* `historical_open_rate`
* `historical_push_count`
* `days_since_last_open`
* `segment`
* `target_opened`

El archivo principal de datos se genera en:

```text
data/raw/openrate_mock.csv
```

La generación del dataset se realiza mediante el script:

```text
src/make_dataset.py
```

## Parámetros del proyecto

Los parámetros principales del proyecto se encuentran en:

```text
params.yaml
```

Este archivo define aspectos como:

* Número de registros del dataset.
* Semilla aleatoria.
* Proporción de datos para prueba.
* Parámetros de los modelos.
* Métrica principal para seleccionar el mejor modelo.

## Instalación del entorno

Para instalar las dependencias del proyecto se utiliza Poetry.

Desde la raíz del repositorio, ejecutar:

```bash
poetry install --no-root
```

En algunos equipos Windows también puede ejecutarse como:

```bash
py -m poetry install --no-root
```

## Reproducción del pipeline con DVC

El proyecto cuenta con un pipeline reproducible mediante DVC.

Para reproducir el flujo de generación de datos, ejecutar:

```bash
poetry run dvc repro
```

O en Windows, si Poetry no está reconocido directamente:

```bash
py -m poetry run dvc repro
```

Este comando utiliza el archivo:

```text
dvc.yaml
```

y actualiza el archivo:

```text
dvc.lock
```

## Entrenamiento de modelos

El entrenamiento se realiza mediante el archivo:

```text
src/train.py
```

Para ejecutar el entrenamiento:

```bash
poetry run python src/train.py
```

O en Windows:

```bash
py -m poetry run python src/train.py
```

El script entrena dos modelos de clasificación:

* Regresión logística.
* Random Forest.

## Seguimiento de experimentos con MLflow

Los experimentos se registran mediante MLflow.

Para abrir la interfaz de MLflow:

```bash
poetry run mlflow ui
```

O en Windows:

```bash
py -m poetry run mlflow ui
```

Luego abrir en el navegador:

```text
http://127.0.0.1:5000
```

En MLflow se pueden revisar los modelos entrenados, sus parámetros y métricas de desempeño.

## Resultados generados

Después del entrenamiento, el proyecto genera los siguientes archivos:

```text
outputs/metrics.json
outputs/model_comparison.csv
models/best_model.joblib
```

El archivo `metrics.json` contiene el mejor modelo seleccionado y las métricas de comparación.

El archivo `model_comparison.csv` contiene una tabla comparativa de los modelos entrenados.

El archivo `best_model.joblib` corresponde al mejor modelo guardado.

## Métricas utilizadas

Para comparar los modelos se utilizaron métricas de clasificación como:

* Accuracy
* Precision
* Recall
* F1-score
* ROC-AUC

La métrica principal definida en `params.yaml` fue:

```text
f1_score
```

## Flujo de trabajo con GitHub

El proyecto se desarrolló usando ramas de trabajo independientes y Pull Requests hacia la rama `main`.

Ramas utilizadas durante el desarrollo:

```text
feature/project-setup
feature/data-pipeline
feature/team-documentation
feature/dvc-pipeline
feature/model-training
feature/readme-final
```

Cada avance fue integrado mediante Pull Requests, evitando modificar directamente la rama `main`.

## Equipo de trabajo

La información de integrantes, roles y responsabilidades se encuentra en:

```text
TEAM.md
```

## Comandos principales del proyecto

```bash
poetry install --no-root
poetry run dvc repro
poetry run python src/train.py
poetry run mlflow ui
```

En Windows, si Poetry no se reconoce directamente:

```bash
py -m poetry install --no-root
py -m poetry run dvc repro
py -m poetry run python src/train.py
py -m poetry run mlflow ui
```

## Estado final del proyecto

El repositorio contiene:

* Gestión del entorno con Poetry.
* Versionamiento y pipeline reproducible con DVC.
* Dataset mock para predicción de Open Rate.
* Entrenamiento de dos modelos de clasificación.
* Seguimiento de experimentos con MLflow.
* Comparación de métricas.
* Modelo final guardado.
* Documentación del equipo y flujo de reproducción.
