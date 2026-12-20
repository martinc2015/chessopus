# Entrenamiento de ChessOpus

Los pesos que usa el juego están en `data/nk_martin/style-v2/`. El ajuste de 1 hora es independiente del entrenamiento acumulativo posterior. Las últimas 2 horas partieron del estado de 4 horas y procesaron 559.572 posiciones adicionales. En la prueba de 917 posiciones reservadas, el ajuste de 6 horas coincidió en 440 jugadas, igual que el de 4 horas (sin contar el filtro táctico aparte).

## Archivos

- `checkpoint_4h.json` y `checkpoint_6h.json`: estados originales de las dos corridas.
- `resume_from_4h.json`: checkpoint de arranque para recrear la continuación de dos horas.
- `parent_4h.json`: ajuste publicado a las cuatro horas, usado como referencia de comparación.
- `continue_6h.py` y `style_extended.py`: código de la continuación. Usa como referencia el motor de 5.1.1 en `engine/training_baseline_511.py`, no el motor ya entrenado por seis horas.
- `history/` conserva el código de etapas y simulaciones históricas. Los resultados grandes, partidas crudas y bases locales no se publican en este repositorio.

## Reanudar desde las 4 horas (opcional)

Para jugar **no** hace falta este paso. Hace falta el corpus original, en PGN, en `training/corpus/chesscom/` y `training/corpus/lichess/`. El entrenador verifica la huella de los conjuntos de partidas; una exportación posterior puede no coincidir. Copiá `resume_from_4h.json` a `state.json` dentro de `training/`, ejecutá `python -m training.continue_6h --seconds 21600 --workers 4` desde la raíz. Los resultados quedan en `training/`; no modifica los pesos activos ni publica nada. Una corrida de tiempo fijo puede procesar distinta cantidad de posiciones en otro hardware.

## Continuación de cinco minutos (5.1.5)

`checkpoint_6h05.json` guarda el estado final de la continuación. Para reproducir la corrida con el mismo corpus, ejecutá `python -m training.continue_5m --workers 4`. Si no hay un estado de trabajo, parte del checkpoint de 6 horas y de los pesos publicados en 5.1.4. Escribe `state_5m.json` y `candidate_6h05.json` sin modificar los pesos de la app.

## Diez minutos adicionales (5.1.6)

`checkpoint_6h15.json` guarda el estado después de 6 h 15 min de la corrida acumulativa. `python -m training.continue_10m --workers 4` reproduce el tramo final desde el checkpoint de 6 h 05 min si tenés el mismo corpus. Los resultados se escriben aparte; no modifica el modelo activo.

## Cerrar finales ganados con dama

`python -m training.train_queen_endgame --corpus <carpeta-de-PGN> --output data/nk_martin/queen_endgame_v1.json` usa las subcarpetas `chesscom` y `lichess`. El conjunto de prueba separa partidas completas; no se publican las partidas ni jugadas individuales del entrenamiento. El perfil prioriza alternativas que conservan una gran ventaja, sin cambiar la política normal fuera de este tipo de final. Stockfish comprueba las alternativas y da prioridad al mate forzado.

## Auditoría final del piloto del 20 de diciembre de 2026

Se conserva el modelo de 5.1.7. El piloto terminó con 8 h 1 min 43 s de
cómputo efectivo, 11.083.872 pasos y seis réplicas de ranking. Las
9.931.149.312 muestras acumuladas incluyen reutilización. El ajuste dispuso de
75.544 decisiones de entrenamiento tras las exclusiones. El
[manifiesto del checkpoint](checkpoint_deep_pilot_2026-12-20.json) registra las
huellas, los pasos seleccionados y las métricas completas.

Validación histórica sobre 4.209 decisiones de 106 partidas. La pérdida
logarítmica (NLL) se expresa en nats.

| Modelo | Top 1 | Top 3 | Top 5 | MRR | NLL |
| --- | ---: | ---: | ---: | ---: | ---: |
| 5.1.7 | 53,81 % | 80,14 % | 88,33 % | 0,6860 | 2,8917 |
| Continuación | 53,67 % | 80,16 % | 88,33 % | 0,6853 | 2,8889 |
| Ranking | 53,55 % | 79,78 % | 88,22 % | 0,6839 | 2,8643 |

El ranking asignó en promedio mejor probabilidad a la jugada humana. 5.1.7
tuvo la mejor primera elección y el mejor MRR en validación. En la prueba
histórica de 4.315 decisiones, la continuación ganó un acierto Top 1 y el
ranking perdió uno. Ambos intervalos pareados al 95 % incluyen cero. Se
registraron 179, 190 y 205 errores graves respectivamente en 3.835 decisiones
auditadas. Los tres modelos convirtieron 4 de 4 finales de dama.

Se reconstruyó el corpus a partir de los PGN y coincidió su huella. Se
verificaron la legalidad de las etiquetas, las divisiones temporales, la
ausencia de IDs o secuencias completas compartidas entre divisiones y la
exclusión de 206 filas de entrenamiento que compartían posición con validación
o prueba. Se reprodujeron los resultados desde la caché local. La huella del
prefijo del corpus usado por la referencia histórica difiere de la esperada.
El repertorio de 5.1.7 ya contiene la jugada humana exacta en 430 decisiones
de validación y 499 de prueba. Hubo cero partidas posteriores al corte
disponibles para una prueba independiente. La evidencia favorece conservar
5.1.7 para reproducir el estilo, con esa limitación de independencia.

Se verificaron el checkpoint final, su respaldo con los mismos pesos y
optimizador, los 35 artefactos y la copia local de 5.1.7 en
`.local-training/5.1.7/`. El checkpoint y sus respaldos binarios se conservan
en `.local-training/pilot/`. La prueba local de la app verificó el modelo
activo por su huella, el filtro táctico, el juego con blancas y negras con
reloj y una partida sin reloj completa de 72 medias jugadas. Una prueba
histórica de `tests.test_personal` requiere el archivo local ausente
`data/nk_martin/style-v2/recent/splits.json`.

### PythonAnywhere

Los endpoints públicos `/api/health` y `/api/clone` confirmaron la instancia
operativa con el modelo 5.1.7 esperado. El árbol versionado previo a la
auditoría ocupa 18,6 MiB y el modelo activo, incluido en esa cifra, 4,9 MiB.
La partida local en Windows registró picos de 236,4 MiB en Python y 321,3 MiB
en el proceso Stockfish. Son medidas locales. El límite publicado es 3 GB
por proceso y la cuota gratuita de disco es 512 MiB.
[Límite de RAM](https://help.pythonanywhere.com/pages/RAMLimit) ·
[Cuota de disco](https://help.pythonanywhere.com/pages/DiskQuota)

En Linux la app requiere Stockfish 19 en `PATH` o en la ruta indicada por
`CHESSOPUS_STOCKFISH`. La huella de almacenamiento de una instalación nueva
depende del binario Linux, del entorno Python y del espacio disponible en la
cuenta. Las dependencias de producción instaladas en Windows ocuparon
726 MiB. Se verificó la instancia existente mediante su API pública. La
cuota libre y el consumo de procesos en el servidor siguen sin medir.
