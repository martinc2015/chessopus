"""Etapa 5 de ChessOpus. Los artefactos grandes viven fuera del proyecto."""

from pathlib import Path

from engine.personal import ACTIVE

DATA = ACTIVE.parents[1]
PUBLIC = DATA / "style-v7"
STORE = Path("I:/ChessOpus-etapa5")
ACTIVE_SHA = "c109279b12b8c43acf6ff07c3a6f403367a20b32a149b99bc6fe44b11db8bd63"
TOTAL = 50_000
