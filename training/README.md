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
