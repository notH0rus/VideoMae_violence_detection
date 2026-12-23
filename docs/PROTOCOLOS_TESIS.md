# Contraste de objetivos e hipótesis

El documento de contrastación original exige una referencia comparable para
HE1, evaluación externa para HE2 y comparación pareada para HE3. Estas
implementaciones permiten obtener esa evidencia, con las limitaciones que
siguen. No garantizan que las hipótesis se confirmen.

## HE1 Aprendizaje bajo un presupuesto fijo

`run_convergence.py` prepara primero `protocol.json`; `--execute` ejecuta el
protocolo cerrado y `analyze_convergence.py` produce el resumen. Se comparan
seis pares de semillas (42–47), 15 épocas por tratamiento, usando solo RWF.
Cada par recibe los mismos tensores iniciales, muestreo y aumentación
controlados mediante generadores de datos independientes de la arquitectura.

La referencia entrena **solo classifier**, con encoder y `fc_norm` congelados.
El tratamiento ajusta los dos últimos bloques, `fc_norm` y classifier. Ambos
usan batch físico 2, acumulación 8, AdamW con lr 1e-5 y weight decay 0.05,
warmup 0.2 y las mismas particiones. Se alterna el orden de los tratamientos.
Esta es una comparación bajo esa configuración común; no una búsqueda del
mejor learning rate de cada estrategia ni una ablación de cada componente.

El criterio operacional es pérdida de validación ≤0.30 en dos épocas
consecutivas. El tiempo de llegada es la segunda época. Si no se llega se
registra censura y se usa el límite de 15 épocas para el resultado restringido,
sin inventar una época de llegada. Se comparan las diferencias pareadas de
épocas restringidas con una prueba de signos exacta bilateral, alfa nominal
0.05. No se tratan las épocas como observaciones independientes. Pasos,
segundos y pérdida integrada son descriptivos secundarios. Seis pares no
constituyen un cálculo formal de potencia.

El criterio se fija antes de estas réplicas pero después de conocer la ejecución
RWF original. La comparación es exploratoria. No demuestra convergencia
matemática ni superioridad de todo fine tuning frente a cualquier referencia.
Los tiempos incluyen carga/preprocesamiento dentro de época, no toda la
preparación y guardado; la auditoría concurrente puede afectar los primeros
tiempos. La conclusión principal se basa en épocas, no en esos segundos.

```bash
.venv/bin/python src/run_convergence.py --manifest data/dataset_manifest_rwf_clean.csv
.venv/bin/python src/run_convergence.py --manifest data/dataset_manifest_rwf_clean.csv --execute
```

No repetir estos comandos para iniciar una segunda copia mientras la misma
comparación esté en curso. Las ejecuciones incompletas se conservan para revisión.

## HE2 y HE3 Evaluación externa exploratoria

RLVS fue evaluado históricamente. El protocolo actual no convierte esa exposición
en un test nunca visto. Se mantienen los T0/T1 exactos del experimento original
RWF y no se eligen checkpoints ni umbrales según RLVS.

`audit_rlvs.py` inventaría todos los archivos, decodifica cada frame en lotes
a 64×64, verifica los 16 frames de entrada también a resolución original,
compara SHA-256 y busca coincidencias perceptuales temporalmente ordenadas con
el mismo propietario. Se comprueban todos los splits del RWF original.
`run_external.py` verifica además el preprocesamiento real completo antes de
cerrar datos y modelos. El cierre incluye huellas del código, pesos, manifiesto,
procesador y contenidos de video; `evaluate.py` lo comprueba antes y después.

La enmienda conservadora de auditoría excluye todos los candidatos no adjudicados
visualmente, incluidas sospechas internas, y mantiene su motivo. No los declara
duplicados confirmados. Esto puede excluir escenas diferentes y cambiar mucho
la composición y el balance del conjunto. Se informarán todos los conteos;
los resultados describen **el subconjunto retenido**, no todo RLVS. La primera
auditoría v1 se conservó como exploratoria y se sustituyó por v2 para excluir
también ambos miembros de copias exactas con etiquetas contradictorias. La
versión v3 identifica candidatos históricos por carpeta y nombre de archivo,
sin depender de la ruta absoluta del equipo; conserva los mismos 985 elegibles.

```bash
.venv/bin/python src/audit_rlvs.py --output-dir runs/rlvs_external_v3 \
  --ref-manifest data/dataset_manifest.csv --historical-candidates data/rlvs_duplicates.csv
.venv/bin/python src/run_external.py --run-dir runs/rlvs_external_v3
.venv/bin/python src/run_external.py --run-dir runs/rlvs_external_v3 --execute
```

La medida principal es Δaccuracy. Se reportan además precisión, recall, F1,
FPR, FNR y AUC con probabilidades. McNemar exacto es bilateral y nominal,
alfa 0.05. Los intervalos percentiles usan 10000 remuestreos pareados y
semilla 42, agrupando por fuente cuando se conoce. Si la agrupación es
incompleta los intervalos se etiquetan como condicionales; no se inventan
fuentes a partir de los nombres. Ningún p prueba por sí solo independencia,
generalización universal ni diferencia de F1.

El programa de análisis específico es `analyze_external.py`. El analizador
histórico `analyze_rwf.py` permanece disponible para los resultados internos.
La evaluación externa no modifica las etiquetas en función de sus errores.

## Integración y estado de las hipótesis

```bash
.venv/bin/python src/thesis_status.py
```

El estado solo indica comparación terminada cuando existen los análisis de
las dos ramas. Conserva expresamente pendiente la confirmación independiente
que no pueden aportar los datos históricamente expuestos. El capítulo de
resultados debe separar validación interna, réplica de aprendizaje y evaluación
externa exploratoria. La hipótesis general se discutirá integrando estas tres
fuentes, sin convertir automáticamente evidencia favorable en confirmación.

Los CSV y JSON de evidencia pueden publicarse; videos, pesos y cachés de
decodificación permanecen fuera de Git. Las huellas de los archivos originales
son dependientes de sus bytes; al adaptar rutas a otro equipo se conservará
la correspondencia mediante `video_id` y SHA-256 de contenido.

Referencias metodológicas: [prueba binomial exacta](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.binomtest.html),
[bootstrap](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html).
