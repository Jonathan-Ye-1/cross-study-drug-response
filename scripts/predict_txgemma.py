"""Generate numeric predictions with an optional LoRA adapter."""

import argparse
import json
from pathlib import Path
import re


def parse_number(text):
    text = text.strip()
    pattern = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
    if not re.fullmatch(pattern, text):
        return None
    value = float(text)
    import math

    return value if math.isfinite(value) else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompts", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model", default="google/txgemma-2b-predict")
    parser.add_argument("--revision")
    parser.add_argument("--adapter")
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("Use a CUDA GPU for the initial inference configuration.")
    tokenizer = AutoTokenizer.from_pretrained(args.adapter or args.model, revision=None if args.adapter else args.revision)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, revision=args.revision,
        torch_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
    )
    if args.adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.adapter)
    model.to("cuda").eval()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as stream:
        for line in Path(args.prompts).read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            tokens = tokenizer(record["prompt"], return_tensors="pt").to("cuda")
            with torch.inference_mode():
                generated = model.generate(**tokens, max_new_tokens=32, do_sample=False, pad_token_id=tokenizer.pad_token_id)
            answer = tokenizer.decode(generated[0, tokens.input_ids.shape[1]:], skip_special_tokens=True)
            stream.write(json.dumps({"record_id": record["record_id"], "prediction": parse_number(answer), "raw_output": answer}) + "\n")


if __name__ == "__main__":
    main()
