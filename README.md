# Jelly Bilingual Golf

Ultra-compact bilingual (Chinese + English) neural classifiers compiled to sub-1KB Jelly SBCS programs, inspired by the 96-byte MNIST classifier in Jelly.

## Directory Layout
- `jelly_engine/`: Jelly reverse-engineering reference, feature extractors, chaotic weight dictionaries, and SBCS byte compiler.
- `datasets/`: Bilingual digit & character dataset builders.
- `trainers/`: Quantized / discrete weight optimization trainers.
- `models/`: Compiled `.jelly` programs and evaluation artifacts.
- `web_demo/`: Interactive browser demo.
- `tests/`: Automated verification and bit-exact equivalence suites.
- `docs/`: Technical documentation and benchmarks.
