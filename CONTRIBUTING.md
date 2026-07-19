# Contributing
Use Python 3.11 or 3.12 and TensorFlow 2.21.x. Run `ruff check .`, clang-format verification,
`pytest -q -m 'not gpu'`, and a clean wheel smoke test. CUDA changes require results from the
self-hosted GPU workflow. Add numerical tests for every kernel behavior change.
