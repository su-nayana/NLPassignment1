"""Intelligent, explainable spell checker (NLP Applications - Assignment 1, PS3)."""


def __getattr__(name):  # lazy import keeps `python build_resources.py` independent of the checker
    if name in ("IntelligentSpellChecker", "CheckerParams"):
        from . import checker
        return getattr(checker, name)
    raise AttributeError(name)
