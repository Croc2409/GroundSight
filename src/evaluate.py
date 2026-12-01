"""POPE evaluation metrics and per-object hallucination failure diagnostics."""

from typing import Dict, Tuple

import pandas as pd
import torch
from tqdm import tqdm


def compute_pope_metrics(df: pd.DataFrame) -> Dict[str, float]:
    """Compute Accuracy, FPR, Precision, Recall, F1, Yes Ratio, and Yes-No Bias."""
    total = len(df)
    tp = int(((df["prediction"] == "yes") & (df["ground_truth"] == "yes")).sum())
    tn = int(((df["prediction"] == "no") & (df["ground_truth"] == "no")).sum())
    fp = int(((df["prediction"] == "yes") & (df["ground_truth"] == "no")).sum())
    fn = int(((df["prediction"] == "no") & (df["ground_truth"] == "yes")).sum())
    unclear = int((df["prediction"] == "unclear").sum())

    accuracy = (tp + tn) / total if total > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    yes_ratio = float((df["prediction"] == "yes").sum()) / total if total > 0 else 0.0

    return {
        "N": total,
        "TP": tp,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "Unclear": unclear,
        "Accuracy": accuracy,
        "FPR": fpr,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "Yes_Ratio": yes_ratio,
        "Yes_No_Bias": yes_ratio - 0.5,
    }


def summarize_pope_results(results_df: pd.DataFrame) -> pd.DataFrame:
    """Return per-category (random/popular/adversarial) and overall POPE summary."""
    rows = []
    for category in ("random", "popular", "adversarial"):
        m = compute_pope_metrics(results_df[results_df["category"] == category])
        m["Category"] = category
        rows.append(m)
    overall = compute_pope_metrics(results_df)
    overall["Category"] = "overall"
    rows.append(overall)
    cols = ["Category", "N", "Accuracy", "FPR", "Precision", "Recall", "F1", "Yes_Ratio", "Yes_No_Bias", "Unclear"]
    return pd.DataFrame(rows)[cols]


def analyze_object_hallucinations(
    results_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Compute per-object False Positive Rate and Adversarial-vs-Random shift."""
    diag = results_df.copy()
    diag["object"] = (
        diag["question"]
        .str.extract(r"^Is there (?:a|an) (.+?) in the image\?$", expand=False)
        .fillna("unknown")
        .str.lower()
    )
    neg = diag[diag["ground_truth"] == "no"].copy()
    neg["is_fp"] = neg["prediction"] == "yes"

    object_fpr = (
        neg.groupby(["category", "object"])
        .agg(
            Negative_Queries=("prediction", "size"),
            False_Positives=("is_fp", "sum"),
            Unclear=("prediction", lambda x: (x == "unclear").sum()),
        )
        .reset_index()
    )
    object_fpr["FPR"] = object_fpr["False_Positives"] / object_fpr["Negative_Queries"]

    pivot = object_fpr.pivot(index="object", columns="category", values="FPR").fillna(0).reset_index()
    for split in ("random", "popular", "adversarial"):
        if split not in pivot.columns:
            pivot[split] = 0.0
    pivot["Adversarial_minus_Random"] = pivot["adversarial"] - pivot["random"]
    pivot = pivot.sort_values("Adversarial_minus_Random", ascending=False)
    return object_fpr, pivot


def evaluate_model_on_pope(
    model,
    processor,
    pope_dataset,
    compute_dtype: torch.dtype,
    max_new_tokens: int = 10,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Run greedy evaluation across all 9,000 POPE queries."""
    model.eval()
    input_device = next(model.parameters()).device
    records = []

    for i in tqdm(range(len(pope_dataset)), desc="Evaluating on POPE"):
        sample = pope_dataset[i]
        prompt = (
            f"USER: <image>\n{sample['question']} "
            "Please answer with only 'Yes' or 'No'. ASSISTANT:"
        )
        inputs = processor(text=prompt, images=sample["image"].convert("RGB"), return_tensors="pt")
        inputs = {
            k: (v.to(device=input_device, dtype=compute_dtype) if torch.is_floating_point(v) else v.to(input_device))
            for k, v in inputs.items()
        }
        prompt_len = inputs["input_ids"].shape[1]
        with torch.no_grad():
            gen_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=processor.tokenizer.eos_token_id,
            )
        resp = processor.decode(gen_ids[0][prompt_len:], skip_special_tokens=True).strip().lower()
        pred = "yes" if "yes" in resp else ("no" if "no" in resp else "unclear")
        records.append({
            "question_id": sample["question_id"],
            "question": sample["question"],
            "ground_truth": sample["answer"].lower(),
            "prediction": pred,
            "category": sample["category"],
            "image_source": sample["image_source"],
        })

    results_df = pd.DataFrame(records)
    return results_df, summarize_pope_results(results_df)
