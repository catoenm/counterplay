"""New language-model throughput implementation; no import-time execution.

This package is separate from every closed experiment. Its presence authorizes
neither model execution nor provider operations. CPU tests use synthetic models
and scripted policies; CUDA numerical admission and measured GPU throughput are
still required for a new, separately authorized experiment.
"""
