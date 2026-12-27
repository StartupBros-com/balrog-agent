"""Pick the game module from the benchmark's own instruction text."""
import importlib

MARKERS = [
    ("You are an agent playing NetHack", "nethack", "NetHack"),
    ("You are an agent playing MiniHack", "minihack", "MiniHack"),
    ("You are an agent playing Crafter", "crafter", "Crafter"),
    ("You are an agent playing TextWorld", "textworld", "TextWorld"),
    ("Baba Is You is a puzzle game", "babaisai", "Baba"),
    ("You are an agent playing a simple navigation game", "babyai", "BabyAI"),
]


def make_game(instruction):
    for marker, module, cls in MARKERS:
        if marker in instruction:
            return getattr(importlib.import_module(f"{__name__}.{module}"), cls)(instruction)
    raise ValueError(f"unknown game: {instruction[:80]!r}")
