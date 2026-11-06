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
