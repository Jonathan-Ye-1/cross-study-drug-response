"""Fine-tune TxGemma with answer-only LoRA supervision."""

import argparse
import json
from pathlib import Path


def read_examples(path, tokenizer, max_length):
    examples = []
    record_ids = set()
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        if record["record_id"] in record_ids:
            raise ValueError("Duplicate prompt record ID.")
        record_ids.add(record["record_id"])
        prefix = tokenizer(record["prompt"], add_special_tokens=True)["input_ids"]
        answer = tokenizer(" " + record["answer"], add_special_tokens=False)["input_ids"]
        answer.append(tokenizer.eos_token_id)
        if len(prefix) + len(answer) > max_length:
            raise ValueError("Prompt exceeds max_length; revise it without truncating the answer.")
        examples.append({
            "input_ids": prefix + answer,
            "attention_mask": [1] * (len(prefix) + len(answer)),
            "labels": [-100] * len(prefix) + answer,
        })
    if not examples:
        raise ValueError("Prompt file is empty.")
    return examples, record_ids


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", required=True)
    parser.add_argument("--validation", required=True)
    parser.add_argument("--config", default="configs/txgemma.json")
    parser.add_argument("--output", required=True)
    parser.add_argument("--revision", help="Use a fixed model revision for recorded runs")
    args = parser.parse_args()

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, DataCollatorForSeq2Seq, Trainer, TrainingArguments, set_seed

    if not torch.cuda.is_available():
        raise RuntimeError("Use a CUDA GPU for the initial training configuration.")
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    set_seed(config["seed"])
    tokenizer = AutoTokenizer.from_pretrained(config["model_id"], revision=args.revision)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    train, train_ids = read_examples(args.train, tokenizer, config["max_length"])
    validation, validation_ids = read_examples(args.validation, tokenizer, config["max_length"])
    if train_ids & validation_ids:
        raise ValueError("Train and validation record IDs overlap.")
    use_bf16 = torch.cuda.is_bf16_supported()
    model = AutoModelForCausalLM.from_pretrained(
        config["model_id"], revision=args.revision,
        torch_dtype=torch.bfloat16 if use_bf16 else torch.float16,
    )
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(
        task_type="CAUSAL_LM", r=config["lora_rank"], lora_alpha=config["lora_alpha"],
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    ))
    settings = TrainingArguments(
        output_dir=args.output,
        learning_rate=config["learning_rate"],
        num_train_epochs=config["epochs"],
        per_device_train_batch_size=config["batch_size"],
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=config["gradient_accumulation_steps"],
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        bf16=use_bf16, fp16=not use_bf16,
        eval_strategy="epoch", save_strategy="epoch",
        load_best_model_at_end=True, metric_for_best_model="eval_loss",
        save_total_limit=2, report_to="none", seed=config["seed"],
        logging_steps=10,
    )
    trainer = Trainer(
        model=model, args=settings, train_dataset=train, eval_dataset=validation,
        data_collator=DataCollatorForSeq2Seq(tokenizer, padding=True, label_pad_token_id=-100),
    )
    trainer.train()
    adapter_path = Path(args.output) / "adapter"
    trainer.save_model(adapter_path)
    tokenizer.save_pretrained(adapter_path)
    config.update({"revision": args.revision, "train_records": len(train), "validation_records": len(validation)})
    (Path(args.output) / "run.json").write_text(json.dumps(config, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
