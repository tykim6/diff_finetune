import argparse
import json
import os
from pathlib import Path
from typing import Dict, List

import torch
from datasets import load_dataset
from peft import LoraConfig, TaskType, get_peft_model
from torch.utils.data import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)


class PromptDataset(Dataset):
    def __init__(self, dataset_split, tokenizer, variant: str, max_length: int):
        self.dataset_split = dataset_split
        self.tokenizer = tokenizer
        self.variant = variant
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.dataset_split)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        example = self.dataset_split[idx]
        prompt = example[f"prompt_{self.variant}"].strip()
        target = example["target"].strip()
        prompt_with_offer = f"{prompt}\n\n<OFFER>: "
        full_text = f"{prompt_with_offer}{target}"

        prompt_ids = self.tokenizer(prompt_with_offer, add_special_tokens=False)["input_ids"]
        full_ids = self.tokenizer(full_text, add_special_tokens=False)["input_ids"]
        # Mask out the prompt tokens so that loss is only computed on the offer completion
        labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids):]

        if self.tokenizer.bos_token:
            prompt_ids = [self.tokenizer.bos_token_id] + prompt_ids
            full_ids = [self.tokenizer.bos_token_id] + full_ids
            labels = [-100] + labels

        if len(full_ids) > self.max_length:
            full_ids = full_ids[: self.max_length]
            labels = labels[: self.max_length]

        attention_mask = [1] * len(full_ids)

        return {
            "input_ids": torch.tensor(full_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        }


def load_splits(data_dir: str):
    data_files = {
        "train": os.path.join(data_dir, "train.jsonl"),
        "validation": os.path.join(data_dir, "val.jsonl"),
        "test": os.path.join(data_dir, "test.jsonl"),
    }
    return load_dataset("json", data_files=data_files)


def prepare_training_components(
    tokenizer,
    dataset,
    variant: str,
    output_dir: Path,
    args: argparse.Namespace,
):
    train_dataset = PromptDataset(dataset["train"], tokenizer, variant, args.max_length)
    eval_dataset = PromptDataset(dataset["validation"], tokenizer, variant, args.max_length)

    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=args.lora_target_modules.split(",") if args.lora_target_modules else None,
    )

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        num_train_epochs=args.epochs,
        learning_rate=args.learning_rate,
        logging_steps=args.logging_steps,
        evaluation_strategy="steps",
        eval_steps=args.eval_steps,
        save_steps=args.save_steps,
        bf16=args.bf16,
        fp16=args.fp16,
        report_to=["none"],
        save_total_limit=2,
    )

    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    return train_dataset, eval_dataset, training_args, lora_config, data_collator


def run_inference(model, tokenizer, dataset_split, variant: str, max_length: int, generation_kwargs: Dict) -> List[Dict[str, str]]:
    results: List[Dict[str, str]] = []
    for example in dataset_split:
        prompt = example[f"prompt_{variant}"].strip()
        prompt_text = f"{prompt}\n\n<OFFER>: "
        inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)
        with torch.no_grad():
            generated = model.generate(**inputs, **generation_kwargs)
        generated_tokens = generated[0][inputs["input_ids"].shape[1]:]
        decoded = tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()
        results.append(
            {
                "player_id": example.get("player_id"),
                "prompt_variant": variant,
                "prompt": prompt,
                "target": example["target"],
                "generated": decoded,
            }
        )
    return results


def fine_tune_model(model_name: str, dataset, args: argparse.Namespace, variant: str, output_dir: Path):
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16 if args.bf16 else torch.float16 if args.fp16 else torch.float32,
        device_map="auto",
    )
    model.config.pad_token_id = tokenizer.pad_token_id

    train_dataset, eval_dataset, training_args, lora_config, data_collator = prepare_training_components(
        tokenizer, dataset, variant, output_dir, args
    )

    model = get_peft_model(model, lora_config)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
        tokenizer=tokenizer,
    )

    trainer.train()
    metrics = trainer.evaluate()
    with (output_dir / "eval_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    # Save LoRA adapter
    trainer.model.save_pretrained(str(output_dir / "adapter"))
    tokenizer.save_pretrained(str(output_dir / "tokenizer"))

    # Run inference on a few held-out examples
    test_subset = dataset["test"].select(range(min(args.inference_examples, len(dataset["test"]))))
    inference_results = run_inference(
        trainer.model,
        tokenizer,
        test_subset,
        variant,
        args.max_length,
        {
            "max_new_tokens": args.max_new_tokens,
            "temperature": args.temperature,
            "top_p": args.top_p,
        },
    )
    with (output_dir / "inference_examples.json").open("w", encoding="utf-8") as f:
        json.dump(inference_results, f, indent=2)

    return metrics


def main():
    parser = argparse.ArgumentParser(description="Fine-tune Qwen models with LoRA on simulated player offers.")
    parser.add_argument("--data-dir", type=str, default="prepared_data")
    parser.add_argument("--output-dir", type=str, default="finetune_runs")
    parser.add_argument("--models", nargs="+", default=["Qwen/Qwen3-4B", "Qwen/Qwen3-14B"])
    parser.add_argument("--variants", nargs="+", default=["full", "thoughts"], choices=["full", "thoughts"])
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=16)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument("--eval-steps", type=int, default=50)
    parser.add_argument("--save-steps", type=int, default=50)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--max-new-tokens", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--inference-examples", type=int, default=3)
    parser.add_argument("--lora-r", type=int, default=64)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--lora-target-modules", type=str, default="")
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--fp16", action="store_true")
    args = parser.parse_args()

    dataset = load_splits(args.data_dir)
    output_root = Path(args.output_dir)
    output_root.mkdir(parents=True, exist_ok=True)

    summary: Dict[str, Dict[str, float]] = {}

    for model_name in args.models:
        model_dir = output_root / model_name.replace("/", "_")
        model_dir.mkdir(parents=True, exist_ok=True)
        summary[model_name] = {}

        for variant in args.variants:
            run_dir = model_dir / variant
            run_dir.mkdir(parents=True, exist_ok=True)
            metrics = fine_tune_model(model_name, dataset, args, variant, run_dir)
            summary[model_name][variant] = metrics.get("eval_loss", float("nan"))

    summary_path = output_root / "summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
