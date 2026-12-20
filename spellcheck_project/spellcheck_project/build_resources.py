"""Run once:  python build_resources.py   (downloads NLTK data, builds n-gram LM + vocabulary cache)."""
from smartspell.resources import build_resources
if __name__ == "__main__":
    build_resources()
