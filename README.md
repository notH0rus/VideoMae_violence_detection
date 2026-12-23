# Fine tuning de VideoMAE con RWF-2000

El entrenamiento utiliza exclusivamente RWF y mide validación interna. Las ramas adicionales permiten comparar estrategias de aprendizaje y evaluar RLVS de forma externa exploratoria. La validación RWF selecciona el checkpoint; sus métricas no equivalen a un test independiente.

## Datos

El manifiesto original `dataset_manifest.csv` conserva los 2000 registros (1600 train y 400 val). La auditoría SHA-256 encontró 11 copias exactas: 5 dentro de train y 6 de val presentes en train. No se borraron videos ni se modificó el original.

El manifiesto activo es `dataset_manifest_rwf_clean.csv`:

| Partición | No violencia | Violencia | Total |
|---|---:|---:|---:|
| train | 798 | 797 | 1595 |
| val | 194 | 200 | 394 |

Las exclusiones están en `dataset_manifest_rwf_clean.exclusions.csv`; el resumen y las huellas del manifiesto están en `dataset_manifest_rwf_clean.audit.json`. Las rutas son absolutas y deberán regenerarse al mover los datos a otro equipo. La auditoría detecta archivos idénticos; no garantiza ausencia de videos recodificados ni de recortes de una misma grabación.

Para reconstruir la depuración con una salida nueva:

```bash
.env/bin/python prepare_rwf.py --source dataset_manifest.csv --output nuevo_manifest_rwf.csv
```

## Comprobaciones y ejecución

```bash
.env/bin/python -m unittest discover -s tests -v
.env/bin/python train.py --dry_run --freeze_layers 10 --num_workers 0
.env/bin/python run_rwf.py
```

El entrenamiento completo necesita CUDA. La ejecución completa usa 15 épocas, batch físico 2, acumulación 8, lr 1e-5, weight decay 0.05, warmup 0.2, 10 bloques congelados y semilla 42. La cabeza binaria y los dos últimos bloques del encoder se entrenan (14 177 282 parámetros; 16.44 %). No hay early stopping: se completan las épocas y se conserva el checkpoint con menor pérdida de validación.

Cada ejecución crea una carpeta nueva en `runs/`. El comando completo genera:

- `experiment.json`: configuración e identidad de datos.
- `checkpoints/initial_model.pt`: T0 exacto antes de entrenar, con cabeza binaria aleatoria.
- `checkpoints/best_model.pt` y `checkpoints/best_model_hf/`: mejor modelo y procesador.
- `historial_entrenamiento.csv`: pérdida ponderada por número de muestras, guardada cada época.
- `resultados_T0_rwf_val.json` y `resultados_T1_rwf_val.json`: métricas sobre los mismos 394 videos de validación.
- `predicciones_*.csv`: ruta, etiqueta real, predicción y probabilidad de violencia.
- matrices de confusión, curva de convergencia y comparación T0/T1.

`--dry_run` también crea una carpeta nueva y nunca utiliza las salidas históricas. Los errores de lectura, aumentación o procesamiento detienen la ejecución. El entrenamiento comprueba rutas y contenido exacto entre particiones antes de cargar el modelo. El comparador exige la misma identidad de muestras y etiquetas para T0/T1.

T0 mide representaciones preentrenadas con una cabeza binaria sin entrenar. La diferencia frente a T1 incluye el aprendizaje de esa cabeza y el ajuste parcial del encoder; no permite separar ambas contribuciones ni afirmar significancia estadística por sí sola.

Los archivos históricos de la raíz y `checkpoints/best_model.pt` se conservan. Para usar el modelo nuevo en `predict.py` o el prototipo, indica explícitamente su ruta; el prototipo acepta la variable `CHECKPOINT_PATH`.

## Cambios que deben reflejarse en la tesis

Actualizar las cifras tras depuración (1595/394), la exclusión de duplicados, la configuración final y las métricas de la nueva carpeta. Describir la aumentación corregida y separar estos resultados de los anteriores, cuyo registro mostró fallos de aumentación. Mantener RLVS como trabajo pendiente hasta ejecutar la evaluación externa. Esta etapa no modifica el documento de tesis.


## Resultados publicados

La [ejecución RWF de 15 épocas](runs/rwf_final_20261106T034838970246Z/README.md) incluye el historial, las predicciones individuales, las métricas T0/T1 y las gráficas. El mejor checkpoint fue el de la época 7: exactitud 92.39 %, precisión 92.08 %, recall 93.00 % y F1 92.54 % sobre 394 videos de validación interna.

Los manifiestos publicados conservan las rutas del equipo donde se realizó el experimento para mantener la trazabilidad de sus huellas. Los videos y los pesos no forman parte del repositorio. En otra máquina, coloca los videos en `datasets/RWF-2000/` y genera manifiestos nuevos sin sobrescribir los registros publicados:

```bash
.env/bin/python explore_dataset.py --dataset-root datasets/RWF-2000 --manifest-out local_manifest.csv
.env/bin/python prepare_rwf.py --source local_manifest.csv --output local_manifest_clean.csv
.env/bin/python train.py --dry_run --manifest_path local_manifest_clean.csv --freeze_layers 10 --num_workers 0
.env/bin/python run_rwf.py --manifest local_manifest_clean.csv
```

Las ejecuciones finales permiten versionar sus CSV, JSON y gráficas; los checkpoints, pruebas breves, logs, cachés y pares de imágenes exploratorias están excluidos mediante `.gitignore`. Los resultados antiguos y de RLVS no se presentan como parte del experimento RWF corregido.

## Análisis complementario del capítulo de resultados

Después del entrenamiento se añadió un análisis exploratorio reproducible:

```bash
.env/bin/python analyze_rwf.py --run-dir runs/rwf_final_<fecha>
```

El comando lee las predicciones T0/T1 y genera `analisis_complementario.json`, `comparacion_pareada.csv`, `errores_T1.csv` y `roc_T0_T1.png`. Rechaza muestras duplicadas, etiquetas discrepantes o salidas ya existentes. Registra huellas de entradas/script y versiones del entorno de análisis. ROC-AUC y McNemar son análisis posteriores sobre validación interna, no confirmación independiente de generalización ni de mejora de convergencia.

La ejecución publicada también incluye `revision_errores_T1.csv`: inspección descriptiva asistida de los 16 fotogramas muestreados en seis errores seleccionados por confianza incorrecta. No equivale a una reanotación experta del video completo y no cambia etiquetas ni métricas. `entorno_revision.json` registra el entorno posterior de revisión y no se presenta como inventario histórico del entrenamiento. Los documentos Word revisados se entregan aparte, en `entregables/`.
## Contrastación de hipótesis y experimentos adicionales

**Estado al cierre por plazo:** RLVS terminó con 985 clips y cero descartes
durante la evaluación. Se detuvo el plan de convergencia: tres entrenamientos
completos, una pareja completa y una ejecución interrumpida. HE1 conserva
evidencia descriptiva y queda sin confirmación estadística comparativa.
Consulta `runs/convergence_v1/README.md` y `docs/ESTADO_HIPOTESIS.md`.

La guía [docs/PROTOCOLOS_TESIS.md](docs/PROTOCOLOS_TESIS.md) relaciona HE1, HE2,
HE3 y HG con los nuevos controles y comandos. La comparación de convergencia
usa seis pares de semillas y una referencia que entrena solo la cabeza.
La rama externa audita RLVS y verifica un cierre de datos/modelos antes de
evaluar los checkpoints exactos T0 y T1. Las conclusiones siguen condicionadas
al diseño: RLVS tuvo exposición previa y aporta evidencia externa exploratoria.

### Revisar RLVS sin videos ni pesos

La evaluación externa publicada se encuentra en `runs/rlvs_external_v3`.
El filtro conservador retuvo 985 clips (322 no violentos y 663 violentos);
las cifras describen ese subconjunto, con las limitaciones de la auditoría.
El analizador de reproducción solo abre los CSV y sus metadatos. Comprueba
las huellas y recalcula métricas, AUC, McNemar e intervalos condicionales:

Para esta revisión bastan las dependencias de `requirements-review.txt`;
no hace falta instalar PyTorch ni descargar los pesos.

```bash
.env/bin/python review_published_results.py \
  --run-dir runs/rlvs_external_v3 \
  --output-dir /tmp/revision_rlvs_csv
```

La carpeta de salida debe ser nueva. Esta revisión permite comprobar las
estadísticas publicadas; la verificación de pesos, congelamiento y videos
se realiza por separado, con los archivos originales disponibles:

```bash
.env/bin/python verify_thesis_runs.py
```

El último comando requiere que las doce ejecuciones comparativas estén
terminadas. La ausencia de esos pesos en Git no impide revisar los CSV.
