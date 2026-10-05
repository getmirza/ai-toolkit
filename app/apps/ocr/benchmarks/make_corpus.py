"""
CLI: (re)generate the committed synthetic benchmark corpus.

Usage (from ``app/``):

    python -m apps.ocr.benchmarks.make_corpus
"""

from __future__ import annotations

from .corpus import build_synthetic_corpus

if __name__ == "__main__":
    build_synthetic_corpus()
    print("synthetic corpus rebuilt under apps/ocr/benchmarks/corpus/")
