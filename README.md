# ChessOpus 5.1.7

ChessOpus es un juego web local contra un motor entrenado para imitar el estilo de `nk_martin`. El modelo y los ajustes activos son los mismos de la [versión publicada](https://martinchess.pythonanywhere.com/?v=5.1.7).

## Jugar en Windows

1. Instalá Python 3.13 de 64 bits y agregalo al PATH.
2. Cloná el repositorio o descargá **Code → Download ZIP** y descomprimilo.
3. Abrí **Abrir Chess Clone.bat**. La primera vez instala las dependencias y, al necesitarlo, descarga Stockfish 19 para Windows x64 desde su distribución oficial. Necesitás conexión en ese primer arranque.
4. Si el navegador no se abre, entrá a [http://127.0.0.1:5000](http://127.0.0.1:5000). Para apagar el servidor, usá **Cerrar Chess Clone.bat**.

No hace falta volver a entrenar ni descargar modelos por separado. El juego funciona con el modelo incluido.

## Inicio manual

```text
git clone https://github.com/martinc2015/chessopus.git
cd chessopus
python -m venv .venv
```

Con el entorno virtual activado (`.venv\Scripts\Activate.ps1` en PowerShell o `source .venv/bin/activate` en Linux/macOS):

```text
python -m pip install -r requirements.txt
python -m flask --app app run --host 127.0.0.1 --port 5000
```

En Linux/macOS instalá **Stockfish 19** para tu sistema. Debe estar en el PATH como `stockfish` o indicado por la variable `CHESSOPUS_STOCKFISH`. El puerto es local. GitHub aloja el código y los modelos; no ejecuta el servidor Flask.

## Entrenamiento

- Modelo base activo: `data/nk_martin/style-v2/active.zip`.
- Ajuste de 1 hora: `personal_extra_v1.json`.
- Corrida de 4 horas: `personal_extra_4h_v1.json`.
- Continuación de 2 horas: `personal_extra_6h_v1.json`. Contiene el ajuste acumulado de las 6 horas; no se suma dos veces a las 4 horas.
- Finales de dama: `data/nk_martin/queen_endgame_v1.json` agrega preferencias aprendidas de partidas ganadas y evita repeticiones evitables en finales claramente ganados.
- También están los modelos históricos exportados, el código y los registros de continuación en [training/](training/README.md).

- Continuación de 5 minutos: `personal_extra_6h05_v1.json`. Es el ajuste acumulado que queda activo, sin sumar dos veces el mismo entrenamiento.

- Continuación de 10 minutos: `personal_extra_6h15_v1.json`. Los ajustes anteriores quedan guardados y no se aplican por duplicado.

La API local `/api/clone` muestra qué modelo y ajustes están activos. Para verificar instalación y partidas: `python -m tests.smoke_release` desde la raíz. No se incluyen bases locales, partidas crudas, credenciales ni entornos virtuales.

## Versión por commit

Como en Chip 'n Dale, la versión se calcula contando los commits de la línea principal desde la versión de referencia (5.1.5). Cada push a `main` ejecuta **Versionar ChessOpus** en GitHub Actions. El flujo guarda el número, la fecha del commit en hora de Córdoba, el autor y el SHA, sin crear otro commit. El artefacto `chessopus-build` trae la app con `build_info.json` para publicar en PythonAnywhere. GitHub no recarga el servidor: se publica ese paquete por separado.

Un clon completo muestra estos datos desde Git. Si descargás el ZIP de código sin el artefacto, puede faltar la fecha y el autor. La página y `/api/clone` muestran el sello del código que está ejecutándose, no el del último commit sin publicar.
