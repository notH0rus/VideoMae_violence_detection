# Fine-tuning de VideoMAE para detección de violencia en video

Código, datos de trazabilidad y evidencia experimental de la tesis
**«Influencia del fine-tuning en VideoMAE-base-finetuned-kinetics para la
detección automática de violencia en video»**.

Se ajusta [`MCG-NJU/videomae-base-finetuned-kinetics`](https://huggingface.co/MCG-NJU/videomae-base-finetuned-kinetics)
sobre RWF-2000 y se compara el modelo antes (**T0**) y después (**T1**) del
ajuste: en la validación interna RWF, en una evaluación externa exploratoria
sobre RLVS y en un prototipo de detección en tiempo real.

## Resultados

| Evaluación | Modelo | Exactitud | Precisión | Recall | F1 |
|---|---|---:|---:|---:|---:|
| RWF validación interna (394 clips) | T0 | 43.40 % | 44.75 % | 49.00 % | 46.78 % |
| | **T1** | **92.39 %** | **92.08 %** | **93.00 %** | **92.54 %** |
| RLVS externa exploratoria (985 clips) | T0 | 51.68 % | 65.77 % | 58.82 % | 62.10 % |
| | **T1** | **91.68 %** | **90.86 %** | **97.44 %** | **94.03 %** |

T0 es el modelo preentrenado con una cabeza binaria sin entrenar. T1 es el
mejor checkpoint (época 7 de 15, menor pérdida de validación).

Limitaciones que condicionan la lectura:

- La validación RWF selecciona el checkpoint; no equivale a un test independiente.
- RLVS tuvo exposición previa durante el desarrollo y el filtro de duplicados
  retiene un subconjunto (985 de 2000). Es evidencia externa **exploratoria**.
- La diferencia T0→T1 mezcla el aprendizaje de la cabeza y el ajuste parcial
  del encoder; no separa ambas contribuciones.
- La comparación de convergencia (HE1) quedó incompleta: 3 de 12 entrenamientos.

El estado de cada hipótesis está en [docs/ESTADO_HIPOTESIS.md](docs/ESTADO_HIPOTESIS.md).

## Estructura del repositorio

```
├── src/                 Código del experimento (ver tabla abajo)
├── data/                Manifiestos RWF/RLVS, exclusiones y auditoría
├── runs/                Evidencia publicada de cada ejecución
│   ├── rwf_final_20261106T034838970246Z/   Entrenamiento y validación RWF
│   ├── rlvs_external_v3/                   Evaluación externa RLVS
│   └── convergence_v1/                     Comparación de aprendizaje (parcial)
├── prototipo/           Servidor web de detección en vivo (FastAPI)
├── docs/                Protocolos y estado de las hipótesis
└── tests/               Pruebas unitarias
```

### Scripts de `src/`

| Etapa | Script | Función |
|---|---|---|
| Entorno | `check_environment.py` | Comprueba GPU, VRAM y carga del modelo base |
| Datos | `download_dataset.py` | Instrucciones para obtener RWF-2000 (no es de descarga pública) |
| | `explore_dataset.py` | Recorre el dataset y genera el manifiesto |
| | `prepare_rwf.py` | Excluye duplicados exactos (SHA-256) y genera el manifiesto limpio |
| | `video_dataset.py` | Dataset de PyTorch: muestreo de 16 frames y aumentación |
| | `check_dataloader.py` | Prueba rápida del DataLoader |
| Entrenamiento | `train.py` | Fine-tuning con bloques del encoder congelados |
| | `run_rwf.py` | Experimento completo: entrenamiento, evaluación T0/T1 y gráficas |
| Evaluación | `evaluate.py` | Métricas y predicciones por video |
| | `comparar_T0_T1.py`, `plot_convergencia.py` | Tabla, gráfico comparativo y curva de pérdida |
| | `analyze_rwf.py` | ROC-AUC, McNemar y comparación pareada |
| RLVS | `audit_rlvs.py` | Auditoría de duplicados RLVS↔RWF |
| | `run_external.py`, `external_validation.py`, `analyze_external.py` | Congelación, evaluación y análisis externo |
| | `build_rlvs_manifest.py` | Herramienta histórica de exploración (no usada en la tesis) |
| Convergencia | `run_convergence.py`, `analyze_convergence.py` | Comparación cabeza sola vs. ajuste parcial |
| Verificación | `verify_thesis_runs.py`, `review_published_results.py`, `thesis_status.py`, `experiment_utils.py` | Huellas, recálculo de estadísticas y estado de hipótesis |
| Inferencia | `inference.py`, `predict.py` | Clasificación de un video con el modelo entrenado |

Los scripts se ejecutan desde la raíz del repositorio. Varios de ellos
(`train.py`, `evaluate.py`, `video_dataset.py`, `audit_rlvs.py`, entre otros)
están registrados por huella SHA-256 en `runs/convergence_v1/protocol.json` y
`runs/rlvs_external_v3/freeze.json`: **no se deben editar** si se quiere
verificar la evidencia publicada. El tag `v1.0-tesis` marca el estado exacto
del código con el que se obtuvieron los resultados.

## Instalación

Requiere Python 3.10 y, para entrenar, una GPU con CUDA.

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m unittest            # pruebas unitarias
.venv/bin/python src/check_environment.py
```

Para revisar solo los resultados publicados (sin PyTorch ni GPU) basta con
`requirements-review.txt`.

## Datos

Los videos y los pesos no forman parte del repositorio. RWF-2000 se solicita a
sus autores; RLVS está disponible en Kaggle. Colócalos en `datasets/RWF-2000/`
y `datasets/RLVS/`.

El manifiesto original [`data/dataset_manifest.csv`](data/dataset_manifest.csv)
tiene 2000 registros (1600 train, 400 val). La auditoría SHA-256 encontró 11
copias exactas (5 dentro de train y 6 de val presentes en train). El manifiesto
activo es [`data/dataset_manifest_rwf_clean.csv`](data/dataset_manifest_rwf_clean.csv):

| Partición | No violencia | Violencia | Total |
|---|---:|---:|---:|
| train | 798 | 797 | 1595 |
| val | 194 | 200 | 394 |

Las exclusiones y huellas están en `data/dataset_manifest_rwf_clean.exclusions.csv`
y `data/dataset_manifest_rwf_clean.audit.json`. La auditoría detecta archivos
idénticos; no garantiza la ausencia de recodificaciones ni de recortes de una
misma grabación.

Los manifiestos publicados conservan las rutas absolutas del equipo original
para mantener la trazabilidad de sus huellas. En otra máquina, genera
manifiestos nuevos sin sobrescribir los publicados:

```bash
.venv/bin/python src/explore_dataset.py --dataset-root datasets/RWF-2000 --manifest-out local_manifest.csv
.venv/bin/python src/prepare_rwf.py --source local_manifest.csv --output local_manifest_clean.csv
```

## Reproducir el experimento RWF

```bash
# Prueba corta del pipeline completo (crea runs/dry_run_<fecha>/)
.venv/bin/python src/train.py --dry_run --manifest_path local_manifest_clean.csv --freeze_layers 10 --num_workers 0

# Experimento completo (crea runs/rwf_final_<fecha>/)
.venv/bin/python src/run_rwf.py --manifest local_manifest_clean.csv
```

Configuración final: 15 épocas, batch físico 2, acumulación 8, lr 1e-5,
weight decay 0.05, warmup 0.2, 10 bloques congelados y semilla 42. Se entrenan
la cabeza binaria y los dos últimos bloques del encoder (14 177 282
parámetros, 16.44 %). No hay early stopping: se conserva el checkpoint con
menor pérdida de validación.

Cada ejecución crea una carpeta nueva en `runs/` con:

- `experiment.json`: configuración e identidad de los datos.
- `checkpoints/initial_model.pt` (T0) y `checkpoints/best_model.pt` (T1).
- `historial_entrenamiento.csv`: pérdida por época.
- `resultados_T0_rwf_val.json` y `resultados_T1_rwf_val.json`: métricas.
- `predicciones_*.csv`: etiqueta real, predicción y probabilidad por video.
- Matrices de confusión, curva de convergencia y comparación T0/T1.

El análisis complementario (ROC-AUC, McNemar, revisión de errores) se describe
en el [README de la ejecución publicada](runs/rwf_final_20261106T034838970246Z/README.md).

## Hipótesis y experimentos adicionales

[docs/PROTOCOLOS_TESIS.md](docs/PROTOCOLOS_TESIS.md) relaciona las hipótesis
HE1, HE2, HE3 y HG con los controles y comandos de cada experimento:

- **Evaluación externa RLVS** ([runs/rlvs_external_v3](runs/rlvs_external_v3/README.md)):
  auditoría de duplicados, congelación de datos y modelos, evaluación de los
  checkpoints exactos T0 y T1.
- **Comparación de aprendizaje** ([runs/convergence_v1](runs/convergence_v1/README.md)):
  cabeza sola frente a ajuste parcial con seis pares de semillas. Se detuvo por
  plazo con tres entrenamientos completos; no hay contraste estadístico.

### Revisar los resultados sin videos ni pesos

```bash
.venv/bin/pip install -r requirements-review.txt
.venv/bin/python src/review_published_results.py \
  --run-dir runs/rlvs_external_v3 \
  --output-dir /tmp/revision_rlvs_csv
```

Comprueba las huellas de los CSV y recalcula métricas, AUC, McNemar e
intervalos. La carpeta de salida debe ser nueva. La verificación de pesos,
congelación y videos (`src/verify_thesis_runs.py`) necesita los archivos
originales y que la comparación de convergencia esté completa.

## Inferencia y prototipo

```bash
# Un video
.venv/bin/python src/predict.py --video ruta/al/video.mp4

# Prototipo web en tiempo real (http://localhost:8000)
cd prototipo && ../.venv/bin/python server.py
```

Ambos usan por defecto el T1 de la ejecución publicada
(`runs/rwf_final_*/checkpoints/best_model.pt`, no incluido en Git). El
prototipo acepta otro modelo mediante la variable `CHECKPOINT_PATH`; sus
parámetros se configuran en [`prototipo/config.py`](prototipo/config.py). Las
métricas offline de la tesis no validan la latencia del sistema en vivo.

## Licencia

[MIT](LICENSE). Los datasets RWF-2000 y RLVS y el modelo base conservan sus
propias licencias y condiciones de uso.
