"""Leakage-free contrastive Yes/No dataset construction from COCO-2014-VL-Enriched."""

from collections import Counter
from itertools import combinations
import random
from typing import Dict, List, Sequence, Tuple

from datasets import Dataset, load_dataset


def extract_numeric_image_id(value: str) -> int:
    """Parse numeric COCO image ID from POPE or COCO string identifiers."""
    return int(str(value).split("_")[-1])


def verify_no_image_leakage(pope_dataset: Dataset, coco_train: Dataset) -> None:
    """Assert zero image-ID overlap between COCO training split and POPE eval set."""
    pope_ids = {extract_numeric_image_id(s) for s in pope_dataset["image_source"]}
    coco_ids = {int(i) for i in coco_train["image_id"]}
    overlap = pope_ids.intersection(coco_ids)
    assert len(overlap) == 0, (
        f"Data leakage detected: {len(overlap)} POPE eval images appear in COCO train."
    )


def _labels_in_example(label_bbox: Sequence[dict]) -> List[str]:
    return sorted({
        item["label"].strip().lower()
        for item in (label_bbox or [])
        if item.get("label")
    })


def _choose_hard_negative(
    present_objects: Sequence[str],
    object_vocabulary: Sequence[str],
    cooccurrence: Counter,
    object_frequency: Counter,
    rng: random.Random,
) -> str:
    present_set = set(present_objects)
    absent = [obj for obj in object_vocabulary if obj not in present_set]
    scores = {
        cand: sum(cooccurrence[tuple(sorted((vis, cand)))] for vis in present_objects)
        for cand in absent
    }
    if max(scores.values()) > 0:
        ranked = sorted(absent, key=lambda o: scores[o], reverse=True)
        return rng.choice(ranked[:10])
    freq_absent = sorted(absent, key=lambda o: object_frequency[o], reverse=True)
    return rng.choice(freq_absent[:10])


def build_contrastive_pope_dataset(
    num_source_images: int = 10_000,
    train_fraction: float = 0.90,
    seed: int = 42,
    pope_split: str = "test",
) -> Tuple[Dataset, Dataset, Dataset]:
    """Load POPE + COCO-2014-VL-Enriched, verify zero overlap, and build balanced
    image-disjoint train/val splits with co-occurrence hard negatives."""
    pope = load_dataset("lmms-lab-encoder/POPE", split=pope_split)
    coco_train = load_dataset("visual-layer/coco-2014-vl-enriched", split="train")
    verify_no_image_leakage(pope, coco_train)

    rng = random.Random(seed)
    candidates = rng.sample(range(len(coco_train)), min(num_source_images * 2, len(coco_train)))
    subset = coco_train.select(candidates)

    selected = []
    for orig_idx, anns in zip(candidates, subset["label_bbox"]):
        labels = _labels_in_example(anns)
        if labels:
            selected.append({"source_index": orig_idx, "present_objects": labels})
        if len(selected) == num_source_images:
            break

    obj_freq: Counter = Counter()
    cooccur: Counter = Counter()
    for item in selected:
        objs = item["present_objects"]
        obj_freq.update(objs)
        for a, b in combinations(objs, 2):
            cooccur[tuple(sorted((a, b)))] += 1
    vocab = sorted(obj_freq.keys())

    def _build_records(items: List[dict]) -> List[dict]:
        recs = []
        for item in items:
            pos = rng.choice(item["present_objects"])
            neg = _choose_hard_negative(item["present_objects"], vocab, cooccur, obj_freq, rng)
            recs.append({
                "source_index": item["source_index"],
                "question": f"Is there a {pos} in the image?",
                "answer": "yes",
                "target_object": pos,
                "example_type": "positive",
            })
            recs.append({
                "source_index": item["source_index"],
                "question": f"Is there a {neg} in the image?",
                "answer": "no",
                "target_object": neg,
                "example_type": "hard_negative",
            })
        rng.shuffle(recs)
        return recs

    def _to_hf_dataset(recs: List[dict]) -> Dataset:
        ds = coco_train.select([r["source_index"] for r in recs])
        drop_cols = [c for c in ds.column_names if c != "image"]
        ds = ds.remove_columns(drop_cols)
        for col in ("question", "answer", "target_object", "example_type"):
            ds = ds.add_column(col, [r[col] for r in recs])
        return ds

    rng.shuffle(selected)
    split_idx = int(len(selected) * train_fraction)
    train_qa = _to_hf_dataset(_build_records(selected[:split_idx]))
    val_qa = _to_hf_dataset(_build_records(selected[split_idx:]))
    return pope, train_qa, val_qa
