"""Model reference resolution and static inspection."""

from .inspector import ModelInspection, inspect_model
from .resolver import ResolvedModel, resolve_model

__all__ = ["ModelInspection", "ResolvedModel", "inspect_model", "resolve_model"]

