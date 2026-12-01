# GroundSight — Diagnosing & Mitigating Object Hallucination in VLMs

Diagnostic framework and 4-bit **QLoRA** mitigation pipeline for reducing object hallucination in **LLaVA-1.5-7B** on the **POPE** (Polling-based Object Probing Evaluation) benchmark.

## Highlights
- **Per-Object & Split Failure Diagnostics:** Quantifies **LLaVA-1.5-7B** hallucination across Random (`FPR 0.0527`), Popular (`0.1000`), and Adversarial (`0.1873`) POPE splits, pinpointing co-occurrence bias in frequent distractors (`truck`, `bowl`, `bottle`, `handbag`).
- **Zero-Leakage Contrastive Dataset:** Constructs **18,000** train / **2,000** validation balanced Yes/No probing pairs from `visual-layer/coco-2014-vl-enriched` using co-occurrence-weighted hard negatives, verified with **0 overlapping image IDs** against POPE (`COCO val2014`).
- **Answer-Token-Masked QLoRA (`r=32`, 1.18% trainable params):** Cuts overall POPE False Positive Ratio by **44%** (`0.1133 → 0.0631`) and Adversarial FPR nearly in half (`0.1873 → 0.0993`), improving overall accuracy (`0.8641 → 0.8672`) and adversarial accuracy (`0.8267 → 0.8487`).
- **Negative Finding on VCD:** Shows that training-free Visual Contrastive Decoding increased FPR (`0.107 → 0.133`) on constrained binary Yes/No probing.

## Results Summary (POPE — 9,000 Queries)

| Model | Setting | Accuracy | FPR ↓ | Precision ↑ | Recall ↑ | Yes–No Bias |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **LLaVA-1.5-7B (Baseline)** | Adversarial | 0.8267 | 0.1873 | 0.8178 | 0.8407 | +0.0140 |
| | Overall | 0.8641 | 0.1133 | 0.8813 | 0.8416 | −0.0226 |
| **QLoRA v1 (`r=16`, 6k)** | Adversarial | 0.8460 | 0.0853 | 0.9011 | 0.7773 | −0.0687 |
| | Overall | 0.8642 | 0.0489 | 0.9408 | 0.7773 | −0.0869 |
| **QLoRA v2 (`r=32`, 18k)** | Adversarial | **0.8487** | **0.0993** | **0.8891** | **0.7967** | −0.0520 |
| | Overall | **0.8672** | **0.0631** | **0.9267** | **0.7976** | −0.0697 |

See [report/Technical_Report.md](report/Technical_Report.md) for the complete analysis and per-object diagnostics.

## Repository Structure

```text
GroundSight/
├── notebooks/
│   └── llava_pope_hallucination_mitigation.ipynb # Full baseline, diagnostics, QLoRA & POPE eval
├── report/
│   └── Technical_Report.md                       # Diagnostic & mitigation report
├── src/
│   ├── data.py                                   # Zero-leakage COCO hard-negative dataset builder
│   ├── evaluate.py                               # POPE metrics & per-object FPR diagnostics
│   └── train_qlora.py                            # 4-bit NF4 QLoRA Trainer & CLI entrypoint
├── requirements.txt
└── .gitignore
```

## Datasets & Sources
Both datasets load automatically via Hugging Face `datasets`:
- **Evaluation Benchmark:** [`lmms-lab-encoder/POPE`](https://huggingface.co/datasets/lmms-lab-encoder/POPE) — 9,000 Yes/No queries over 500 COCO `val2014` images from the POPE benchmark (*Li et al., EMNLP 2023*, [Paper](https://aclanthology.org/2023.emnlp-main.20/), [Official Repo](https://github.com/AoiDragon/POPE)).
- **Contrastive Training Source:** [`visual-layer/coco-2014-vl-enriched`](https://huggingface.co/datasets/visual-layer/coco-2014-vl-enriched) — COCO `train2014` (82,081 annotated images; verified 0 image-ID overlap with POPE eval).
- **Base VLM Backbone:** [`llava-hf/llava-1.5-7b-hf`](https://huggingface.co/llava-hf/llava-1.5-7b-hf).

## Usage

```bash
pip install -r requirements.txt
python -m src.train_qlora --lora-r 32 --lora-alpha 64 --num-source-images 10000
```

Or open [notebooks/llava_pope_hallucination_mitigation.ipynb](notebooks/llava_pope_hallucination_mitigation.ipynb) to explore the full diagnostics and POPE evaluation outputs.
