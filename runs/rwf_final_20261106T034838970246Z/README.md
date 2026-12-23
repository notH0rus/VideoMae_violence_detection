# Ejecución RWF del 5 de noviembre de 2026

El identificador de carpeta usa UTC (6 de noviembre); la ejecución comenzó la noche del 5 de noviembre en America/Lima.

Se entrenó exclusivamente con RWF-2000 depurado: 1595 videos de entrenamiento (798 no violentos y 797 violentos) y 394 de validación (194 no violentos y 200 violentos). La depuración excluyó 11 copias exactas del conjunto original, incluidas 6 de validación presentes en entrenamiento. No detecta necesariamente recortes o recodificaciones.

Se completaron 15 épocas. El checkpoint seleccionado corresponde a la época 7, con pérdida de validación 0.182748. Estos son resultados de validación interna, utilizada también para seleccionar el modelo; no constituyen un test externo ni una prueba de significancia estadística. RLVS no intervino.

| Métrica | T0 | T1 |
|---|---:|---:|
| Exactitud | 43.40 % | 92.39 % |
| Precisión | 44.75 % | 92.08 % |
| Recall | 49.00 % | 93.00 % |
| F1 | 46.78 % | 92.54 % |
| FPR | 62.37 % | 8.25 % |
| FNR | 51.00 % | 7.00 % |

T0 es el estado inicial exacto con cabeza binaria aleatoria sin entrenar. T1 incluye el aprendizaje de esa cabeza y el ajuste de los dos últimos bloques del encoder. Ambos evaluaron los mismos 394 videos, sin descartes. La matriz T1 contiene 178 verdaderos negativos, 16 falsos positivos, 14 falsos negativos y 186 verdaderos positivos.

## Archivos publicados

- [Configuración e identidad de los datos](experiment.json).
- [Historial de las 15 épocas](historial_entrenamiento.csv).
- [Métricas T0](resultados_T0_rwf_val.json) y [métricas T1](resultados_T1_rwf_val.json).
- [Predicciones por video T0](predicciones_T0_rwf_val.csv) y [predicciones por video T1](predicciones_T1_rwf_val.csv). `label` y `prediction`: 0 = no violencia, 1 = violencia. `probability_violence` es la probabilidad de la clase 1.
- [Comparación numérica](tabla_comparativa.csv).
- [Curva de convergencia](curva_convergencia.png), [comparación de métricas](grafico_comparativo.png), [matriz T0](matriz_confusion_T0_rwf_val.png) y [matriz T1](matriz_confusion_T1_rwf_val.png).

Los videos y pesos del modelo no se incluyen en Git. Las rutas absolutas que aparecen en manifiestos y resultados reflejan el equipo original; se conservan para no alterar los registros y sus huellas SHA-256. Es posible consultar todos los resultados sin disponer de esos archivos locales. Para entrenar en otra máquina, reconstruye manifiestos locales siguiendo el README principal.

## Análisis posteriores del capítulo IV

Se conservan los resultados adicionales en `analisis_complementario.json`: AUC de T0 = 0.417719 y de T1 = 0.979974; contingencia de aciertos `[[162, 9], [202, 21]]`; McNemar exacto bilateral con p nominal = 1.2216716785155692e-48. Es un análisis exploratorio posterior sobre la validación utilizada para seleccionar el modelo; no demuestra generalización independiente, mejora comparativa de convergencia ni variabilidad entre semillas.

`comparacion_pareada.csv` conserva las transiciones por muestra; `errores_T1.csv` contiene los 30 errores; `roc_T0_T1.png` representa la discriminación. `revision_errores_T1.csv` registra una inspección descriptiva asistida de seis casos de mayor confianza incorrecta, sin reanotar etiquetas ni cambiar métricas. `entorno_revision.json` pertenece a la revisión posterior. Para reproducir los cálculos se usa `analyze_rwf.py`; no es necesario reentrenar.

## Guía de revisión frente al capítulo IV

Esta correspondencia utiliza la estructura de seis apartados del capítulo revisado y su Anexo 8. Permite revisar las cifras sin disponer de los videos o del checkpoint.

| Apartado del documento | Evidencia para revisar | Comprobación |
|---|---|---|
| 4.1 Condiciones del experimento | `experiment.json`, manifiestos y auditoría en la raíz | 1595 clips train, 394 val; 11 copias excluidas; configuración efectiva |
| 4.2 Convergencia y selección | `historial_entrenamiento.csv`, `curva_convergencia.png` y metadatos de `resultados_T1_rwf_val.json` | 15 épocas; mínimo val_loss en época 7; pérdidas finales y tiempo acumulado |
| 4.3 Rendimiento T0/T1 | `predicciones_*.csv`, `resultados_*.json`, `tabla_comparativa.csv` y matrices PNG | 394 muestras idénticas; T1: TN=178, FP=16, FN=14, TP=186 |
| 4.4 Revisión de errores | `errores_T1.csv` y `revision_errores_T1.csv` | 30 errores; seis casos seleccionados por confianza incorrecta; etiquetas sin cambios |
| 4.5 Análisis complementario | `analisis_complementario.json`, `comparacion_pareada.csv`, `roc_T0_T1.png` | AUC 0.417719/0.979974; 202 correcciones y 9 deterioros; McNemar exploratorio |
| 4.6 Síntesis por objetivos | Registros anteriores y límites descritos en esta guía | Mejora predictiva interna; sin test externo, réplicas ni baseline entrenado solo con la cabeza |
| Anexo 8 | Historial completo, revisión de errores y procedencia del análisis | Versiones de análisis y huellas de entradas/script; distinguir entorno posterior del histórico |

Las imágenes de videos utilizadas para la revisión descriptiva están en los documentos locales, no en este repositorio. La columna `observed_content` describe lo observado en fotogramas muestreados; no acredita una reanotación experta ni una causa demostrada del error.

### Reproducir el análisis sin sobrescribir los resultados publicados

Desde la raíz del proyecto, con las dependencias instaladas:

```bash
RWF_REVISION_DIR="$(mktemp -d)"
cp runs/rwf_final_20261106T034838970246Z/predicciones_T0_rwf_val.csv "$RWF_REVISION_DIR/"
cp runs/rwf_final_20261106T034838970246Z/predicciones_T1_rwf_val.csv "$RWF_REVISION_DIR/"
.venv/bin/python src/analyze_rwf.py --run-dir "$RWF_REVISION_DIR"
```

El análisis utiliza las rutas de los videos como identificadores; no abre los videos ni necesita GPU. La fecha de análisis y las versiones pueden variar entre equipos. Las métricas se pueden contrastar con el JSON publicado. Las huellas guardadas describen las entradas y el script usados para el análisis original; no deben reemplazarse por las de una ejecución posterior.
