# Actividad Integradora 1 - MLOps Open Rate

## Descripción del proyecto

Este repositorio contiene el desarrollo de un mini flujo MLOps para la predicción de Open Rate, es decir, la probabilidad de que un usuario abra una notificación push.

El objetivo principal del proyecto es construir un flujo reproducible, trazable y documentado, integrando herramientas como GitHub, Poetry, DVC y MLflow. El proyecto incluye la generación de un dataset mock, versionamiento de datos, entrenamiento de modelos de clasificación, seguimiento de experimentos y comparación de resultados.

## Problema de negocio

Una empresa de notificaciones digitales desea predecir si un usuario abrirá o no una notificación push. Para ello, se construyó un dataset simulado con variables relacionadas con el usuario, el tipo de campaña, el dispositivo, el horario de envío y el comportamiento histórico de apertura.

La variable objetivo del proyecto es:

```text
target_opened