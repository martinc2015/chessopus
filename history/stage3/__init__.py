"""Auditoría y experimentos reproducibles de ChessOpus, etapa 3."""

from history.importer import ROOT

OUT = ROOT / "style-v5"
V3 = ROOT / "style-v3"
V4 = ROOT / "style-v4"
MODELS = {
    "v2": V3 / "backups/active-cd2d7d865851.zip",
    "v3": V3 / "final.zip",
    "stage2": OUT / "backups/active-c109279b12b8c43acf6ff07c3a6f403367a20b32a149b99bc6fe44b11db8bd63.zip",
}

# Corrección del camino de predicción de los modelos de ranking. Se importa al
# final para evitar ciclos y mantener intactos los SHA de model.py que congelan
# protocol.json y cache-provenance.json.
from . import compat  # noqa: E402,F401
