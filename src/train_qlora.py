"""4-bit QLoRA fine-tuning of LLaVA-1.5-7B on contrastive Yes/No visual probing data."""

import argparse
import inspect

from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
import torch
from transformers import (
    AutoProcessor,
    BitsAndBytesConfig,
    LlavaForConditionalGeneration,
    Trainer,
    TrainingArguments,
)

from .data import build_contrastive_pope_dataset
from .evaluate import evaluate_model_on_pope


def make_yesno_prompt(question: str) -> str:
    return f"USER: <image>\n{question} Please answer with only 'Yes' or 'No'. ASSISTANT:"


class QLoraLlavaYesNoCollator:
    """Masks prompt and padding tokens with -100 so loss applies only to the answer token."""

    def __init__(self, processor, compute_dtype: torch.dtype) -> None:
        self.processor = processor
        self.compute_dtype = compute_dtype

    def __call__(self, examples):
        prompts = [make_yesno_prompt(ex["question"]) for ex in examples]
        full_texts = [f"{p} {ex['answer']}" for p, ex in zip(prompts, examples)]
        images = [ex["image"].convert("RGB") for ex in examples]

        full_batch = self.processor(text=full_texts, images=images, padding=True, return_tensors="pt")
        prompt_batch = self.processor(text=prompts, images=images, padding=True, return_tensors="pt")

        labels = full_batch["input_ids"].clone()
        for row_idx in range(len(examples)):
            prompt_len = int(prompt_batch["attention_mask"][row_idx].sum().item())
            labels[row_idx, :prompt_len] = -100
        labels[full_batch["attention_mask"] == 0] = -100

        if "pixel_values" in full_batch:
            full_batch["pixel_values"] = full_batch["pixel_values"].to(self.compute_dtype)
        full_batch["labels"] = labels
        return full_batch


def main() -> None:
    parser = argparse.ArgumentParser(description="QLoRA fine-tuning + POPE evaluation for LLaVA-1.5-7B.")
    parser.add_argument("--model-id", default="llava-hf/llava-1.5-7b-hf")
    parser.add_argument("--num-source-images", type=int, default=10_000)
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--output-dir", default="outputs/llava_pope_lora_r32")
    parser.add_argument("--adapter-dir", default="outputs/llava_pope_lora_r32_final")
    args = parser.parse_args()

    assert torch.cuda.is_available(), "A CUDA GPU is required for 4-bit QLoRA training."
    compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    pope, train_qa, val_qa = build_contrastive_pope_dataset(num_source_images=args.num_source_images)

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )
    processor = AutoProcessor.from_pretrained(args.model_id)
    if processor.tokenizer.pad_token is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token
    processor.tokenizer.padding_side = "right"

    base_model = LlavaForConditionalGeneration.from_pretrained(
        args.model_id,
        quantization_config=bnb_config,
        torch_dtype=compute_dtype,
        device_map="auto",
    )
    base_model.config.use_cache = False
    base_model = prepare_model_for_kbit_training(base_model)
    base_model.gradient_checkpointing_enable()

    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(base_model, lora_config)
    model.print_trainable_parameters()

    training_kwargs = {
        "output_dir": args.output_dir,
        "num_train_epochs": args.epochs,
        "per_device_train_batch_size": 2,
        "per_device_eval_batch_size": 2,
        "gradient_accumulation_steps": 8,
        "learning_rate": args.lr,
        "lr_scheduler_type": "cosine",
        "warmup_steps": 50,
        "logging_steps": 50,
        "save_steps": 300,
        "save_total_limit": 2,
        "eval_steps": 300,
        "remove_unused_columns": False,
        "label_names": ["labels"],
        "optim": "paged_adamw_8bit",
        "report_to": "none",
        "fp16": compute_dtype == torch.float16,
        "bf16": compute_dtype == torch.bfloat16,
    }
    supported = set(inspect.signature(TrainingArguments.__init__).parameters.keys())
    if "eval_strategy" in supported:
        training_kwargs["eval_strategy"] = "steps"
    elif "evaluation_strategy" in supported:
        training_kwargs["evaluation_strategy"] = "steps"
    if "save_strategy" in supported:
        training_kwargs["save_strategy"] = "steps"
        training_kwargs["load_best_model_at_end"] = True
        training_kwargs["metric_for_best_model"] = "eval_loss"
        training_kwargs["greater_is_better"] = False
    training_kwargs = {k: v for k, v in training_kwargs.items() if k in supported}

    trainer = Trainer(
        model=model,
        args=TrainingArguments(**training_kwargs),
        train_dataset=train_qa,
        eval_dataset=val_qa,
        data_collator=QLoraLlavaYesNoCollator(processor, compute_dtype),
    )
    trainer.train()
    trainer.save_model(args.adapter_dir)
    processor.save_pretrained(args.adapter_dir)

    model.config.use_cache = True
    _, summary_df = evaluate_model_on_pope(model, processor, pope, compute_dtype)
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
