# GroundSight: Diagnosing and Mitigating Object Hallucination in Vision–Language Models

## 1. Problem Overview

Large Vision–Language Models (VLMs) frequently exhibit **object hallucination** — confirming the presence of objects absent from the image due to language priors and object co-occurrence biases rather than visual grounding. This study diagnoses failure modes of **LLaVA-1.5-7B** on the **POPE** benchmark (Li et al., *EMNLP*, 2023) and evaluates parameter-efficient adaptation and decoding-time interventions across **False Positive Ratio (FPR)**, **Accuracy**, **Precision**, **Recall**, and **Yes/No Bias**.

---

## 2. Benchmark & Leakage-Free Training Dataset

- **Evaluation Benchmark:** [`lmms-lab-encoder/POPE`](https://huggingface.co/datasets/lmms-lab-encoder/POPE) ([Li et al., EMNLP 2023](https://aclanthology.org/2023.emnlp-main.20/)) — **9,000** binary Yes/No probing queries over **500** COCO `val2014` images, evenly split across three sampling settings (**3,000** each):
  - **Random:** Absent objects sampled randomly.
  - **Popular:** Absent objects sampled from frequent object categories.
  - **Adversarial:** Absent objects chosen to exploit co-occurrence statistics with visible objects.
- **Contrastive Training Data:** Constructed from [`visual-layer/coco-2014-vl-enriched`](https://huggingface.co/datasets/visual-layer/coco-2014-vl-enriched) (`train` split, 82,081 images). We verified **0 overlapping image IDs** between COCO train and POPE eval (`500` unique images) to guarantee zero data leakage.
- **Co-Occurrence Hard-Negative Mining:** From **10,000** sampled annotated COCO images (80-class vocabulary), each image yields one positive (`"yes"`) and one co-occurrence-weighted hard-negative (`"no"`) query (`9,000 / 1,000` photo-disjoint train/val split → **18,000** training / **2,000** validation examples, strictly 50/50 balanced).

---

## 3. Diagnostic Findings & Interventions

### 3.1 Baseline Failure Analysis (`llava-hf/llava-1.5-7b-hf`)
Evaluating the unmodified baseline across all 9,000 POPE queries reveals sharp degradation as negative distractors become co-occurrence-aligned:
- **FPR climbs 3.5×** from Random (**0.0527**) → Popular (**0.1000**) → Adversarial (**0.1873**).
- High-co-occurrence categories such as `truck` (`FPR 0.5082`), `bowl` (`0.4615`), `bottle` (`0.4468`), `handbag` (`0.4035`), and `backpack` (`0.3864`) exhibit disproportionate adversarial hallucination rates, confirming reliance on co-occurrence priors over visual evidence.

### 3.2 Visual Contrastive Decoding (VCD) — Negative Result
As a training-free baseline, we evaluated VCD (contrasting logits on the original image vs. a blurred image) on a 150-example stratified subset. FPR **increased** from `0.107` to `0.133`, suggesting decoding-time contrastive interventions designed for open-ended captioning do not transfer cleanly to constrained single-token Yes/No probing.

### 3.3 QLoRA Fine-Tuning (v1 vs. v2)
We applied 4-bit NF4 **QLoRA** targeting attention and MLP projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`) with masked causal LM loss computed **exclusively on the answer token**:
- **LoRA v1 (`r=16`, 6,000 examples):** Cut overall FPR by more than half (`0.1133 → 0.0489`) and raised Precision (`0.8813 → 0.9408`), but reduced Recall (`0.8416 → 0.7773`) and shifted Yes/No Bias to `-0.0869`.
- **LoRA v2 (`r=32`, 18,000 examples, 1.18% trainable parameters):** Recovered Recall to **0.7976** while maintaining **0.0631** overall FPR and cutting **Adversarial FPR nearly in half** (`0.1873 → 0.0993`), improving overall Accuracy (`0.8641 → 0.8672`) and Adversarial Accuracy (`0.8267 → 0.8487`).

---

## 4. Full POPE Evaluation Results

| Model | Data | Rank | Split | Accuracy | FPR ↓ | Precision ↑ | Recall ↑ | Yes Ratio | Yes–No Bias |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline** | — | — | Random | 0.8947 | 0.0527 | 0.9411 | 0.8420 | 0.4473 | −0.0527 |
| | | | Popular | 0.8710 | 0.1000 | 0.8938 | 0.8420 | 0.4710 | −0.0290 |
| | | | Adversarial | 0.8267 | 0.1873 | 0.8178 | 0.8407 | 0.5140 | +0.0140 |
| | | | **Overall** | **0.8641** | **0.1133** | **0.8813** | **0.8416** | **0.4774** | **−0.0226** |
| **LoRA v1** | 6,000 | `r=16` | Random | 0.8800 | 0.0173 | 0.9782 | 0.7773 | 0.3973 | −0.1027 |
| | | | Popular | 0.8667 | 0.0440 | 0.9464 | 0.7773 | 0.4107 | −0.0893 |
| | | | Adversarial | 0.8460 | 0.0853 | 0.9011 | 0.7773 | 0.4313 | −0.0687 |
| | | | **Overall** | **0.8642** | **0.0489** | **0.9408** | **0.7773** | **0.4131** | **−0.0869** |
| **LoRA v2** | 18,000 | `r=32` | Random | 0.8830 | 0.0320 | 0.9614 | 0.7980 | 0.4150 | −0.0850 |
| | | | Popular | 0.8700 | 0.0580 | 0.9322 | 0.7980 | 0.4280 | −0.0720 |
| | | | Adversarial | 0.8487 | 0.0993 | 0.8891 | 0.7967 | 0.4480 | −0.0520 |
| | | | **Overall** | **0.8672** | **0.0631** | **0.9267** | **0.7976** | **0.4303** | **−0.0697** |

---

## 5. Conclusions

1. **Co-occurrence mining drives real grounding gains:** Targeted, leakage-free contrastive fine-tuning reduces Adversarial FPR by **8.80 percentage points** (`0.1873 → 0.0993`) while boosting Adversarial Accuracy (`+2.20%`).
2. **Joint metric auditing is essential:** Evaluating FPR in isolation risks rewarding models that simply bias toward `"No"`; tracking FPR, Recall, Accuracy, and Yes/No Bias together exposed the LoRA v1 recall trade-off and guided the `r=32` / 18k recovery in LoRA v2.
