# Comparación de aprendizaje interrumpida por plazo

El usuario pidió detener el trabajo de cómputo para cerrar en diez minutos.
Se conservaron tres entrenamientos completos de 15 épocas: cabeza sola 42,
ajuste parcial 42 y ajuste parcial 43. Cabeza sola 43 quedó interrumpido.
Las demás ejecuciones no comenzaron.

Solo existe una pareja completa. `partial_summary.csv` y `partial_summary.json`
contienen resultados descriptivos de los tres entrenamientos completos.
El ajuste parcial alcanzó el criterio en la época 4 en las dos semillas;
la cabeza sola 42 no lo alcanzó en 15 épocas. No se realizó el contraste
planificado de seis parejas ni se confirmó estadísticamente HE1.

`stopped_by_time_limit.json` registra la interrupción. Los registros parciales
no se presentan como entrenamientos completos. El protocolo original permanece
conservado; completar ese protocolo requiere una ejecución futura explícita.
