"""Cosmos3 processors (T2V tokenization + action/policy)."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from phyai_utils_tools.models.cosmos3.processor_cosmos3 import (
        COSMOS3_VISION_START_TOKEN,
        Cosmos3GenerationOutput,
        Cosmos3GenerationPostProcessor,
        Cosmos3PolicyProcessedInputs,
        Cosmos3PolicyProcessor,
        Cosmos3PolicySample,
        Cosmos3Processor,
        Cosmos3TokenizedPrompt,
        EMBODIMENT_TO_DOMAIN_ID,
        EMBODIMENT_TO_RAW_ACTION_DIM,
        cosmos3_default_negative_prompt,
        cosmos3_generation_caption,
        resolve_domain_id,
        resolve_raw_action_dim,
    )


__all__ = [
    "COSMOS3_VISION_START_TOKEN",
    "Cosmos3GenerationOutput",
    "Cosmos3GenerationPostProcessor",
    "Cosmos3PolicyProcessedInputs",
    "Cosmos3PolicyProcessor",
    "Cosmos3PolicySample",
    "Cosmos3Processor",
    "Cosmos3TokenizedPrompt",
    "EMBODIMENT_TO_DOMAIN_ID",
    "EMBODIMENT_TO_RAW_ACTION_DIM",
    "cosmos3_default_negative_prompt",
    "cosmos3_generation_caption",
    "resolve_domain_id",
    "resolve_raw_action_dim",
]


def __getattr__(name: str):
    # Position helpers run in inference workers without the image processor stack.
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from phyai_utils_tools.models.cosmos3 import processor_cosmos3

    value = getattr(processor_cosmos3, name)
    globals()[name] = value
    return value
