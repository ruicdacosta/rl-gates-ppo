"""Batched JAX motor-level PPO; separate dependencies from the OC experiment."""
import os
os.environ.setdefault("SCIPY_ARRAY_API", "1")
os.environ.setdefault("MPLBACKEND", "Agg")

