"""Classify vLLM-MetaX failures without pretending unknown text is certain."""

from __future__ import annotations

import re
from typing import Any

from ..models import Status

_PATTERNS: tuple[tuple[str, tuple[str, ...], Status, str], ...] = (
    (
        "CONFIGURATION",
        (
            (
                r"input size is not aligned with the quantized weight shape"
                r"[\s\S]{0,240}too large tensor parallel size"
            ),
            r"tokenizer class [A-Za-z0-9_.]+ does not exist or is not currently imported",
        ),
        Status.FAIL,
        (
            "Correct the model/runtime configuration. For a quantized weight-shape "
            "error, reduce tensor_parallel_size or use a TP-compatible checkpoint. "
            "For a missing tokenizer class, align tokenizer_config and Transformers."
        ),
    ),
    (
        "OUT_OF_MEMORY",
        (
            r"out of memory",
            r"\boom\b",
            r"cannot allocate memory",
            r"memory allocation failed",
        ),
        Status.FAIL,
        "Reduce max_model_len/batch size, increase tensor parallelism, or use a smaller checkpoint.",
    ),
    (
        "KERNEL_MISSING",
        (
            r"operator .* does not exist",
            r"no kernel image",
            r"kernel .* not found",
            r"undefined symbol",
            r"not implemented for ['\"]?cuda",
        ),
        Status.FAIL,
        "Install a matching vLLM-MetaX/mcoplib/kernel stack or use a supported quantization path.",
    ),
    (
        "WEIGHT_LAYOUT",
        (
            r"shape mismatch",
            r"size mismatch",
            r"invalid.*qweight",
            r"invalid.*qzeros",
            r"packing",
            r"unexpected key.*qweight",
        ),
        Status.FAIL,
        "Use a checkpoint packing supported by the current MetaX kernel.",
    ),
    (
        "CONFIGURATION",
        (
            r"configuration.*invalid",
            r"unsupported quantization",
            r"quantization .* not supported",
            r"unknown model",
            r"architectures.*not supported",
        ),
        Status.FAIL,
        "Correct the model configuration or choose a supported model/quantization combination.",
    ),
    (
        "ENVIRONMENT",
        (
            r"no devices? found",
            r"driver.*not (?:loaded|available)",
            r"failed to initialize.*(?:maca|cuda)",
            r"device is busy",
            r"connection.*timed out",
        ),
        Status.UNKNOWN,
        "Restore the C500 runtime environment and rerun before rejecting the model.",
    ),
)


def classify_runtime_error(text: str) -> dict[str, Any]:
    lowered = text.lower()
    for category, patterns, status, suggestion in _PATTERNS:
        for pattern in patterns:
            if re.search(pattern, lowered, re.I):
                return {
                    "category": category,
                    "status": status.value,
                    "matched_pattern": pattern,
                    "suggestion": suggestion,
                }
    return {
        "category": "UNCLASSIFIED_RUNTIME",
        "status": Status.UNKNOWN.value,
        "matched_pattern": None,
        "suggestion": "Preserve the evidence bundle and ask the runtime/kernel owner to classify it.",
    }
