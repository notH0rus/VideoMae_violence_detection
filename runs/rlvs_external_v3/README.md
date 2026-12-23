# Evaluación externa exploratoria sobre RLVS

Se inventariaron y decodificaron los 2000 videos locales de RLVS y las 2000
referencias originales de RWF. Se retienen 985 clips: 322 no violentos y 663
violentos. Las 1015 exclusiones conservadoras están registradas por archivo.

Hay un grupo de contenido exactamente idéntico con etiquetas opuestas; ambos
archivos se excluyen. Las coincidencias perceptuales no están adjudicadas
visualmente y no se presentan como duplicados confirmados. Se excluyen todas
las sospechas sin resolver. Este filtro puede producir falsos positivos y
cambia fuertemente la composición del conjunto. Los resultados corresponden
al subconjunto retenido, no a todo RLVS.

RLVS tuvo exposición histórica. El análisis es externo exploratorio y la
agrupación por fuente sigue incompleta. Los intervalos son condicionales a
esa agrupación. No equivalen a una confirmación independiente.

El cierre `freeze.json` verifica datos, modelos y código antes y después de
la evaluación. Los checkpoints son exactamente T0 y T1 de la ejecución RWF
publicada. El análisis y las cifras se generan después de ejecutar
`src/run_external.py --run-dir runs/rlvs_external_v3 --execute`.

## Resultado obtenido

T0: exactitud 51,68 % y F1 62,10 %. T1: exactitud 91,68 % y F1 94,03 %, con FPR 20,19 %. Se evaluaron los mismos 985 clips con cero descartes. McNemar nominal exploratorio p = 2,0051e-95. Las limitaciones anteriores permanecen.
