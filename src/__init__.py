"""GroundSight — Diagnosing and mitigating object hallucination in Vision-Language Models."""

from .data import build_contrastive_pope_dataset, verify_no_image_leakage
from .evaluate import compute_pope_metrics, analyze_object_hallucinations, evaluate_model_on_pope
from .train_qlora import QLoraLlavaYesNoCollator, make_yesno_prompt

__all__ = [
    "build_contrastive_pope_dataset",
    "verify_no_image_leakage",
    "compute_pope_metrics",
    "analyze_object_hallucinations",
    "evaluate_model_on_pope",
    "QLoraLlavaYesNoCollator",
    "make_yesno_prompt",
]
