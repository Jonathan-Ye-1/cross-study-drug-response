"""Extract molecular features from the pinned local IBM MoLFormer checkpoint."""
import argparse
from pathlib import Path
import json
import sys
from time import perf_counter

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--snapshot-info", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    start = perf_counter()
    torch.set_num_threads(4)
    torch.manual_seed(42)
    sys.path.insert(0, str(args.project / "results/chemberta_frozen_20261208"))
    from prepare_chemberta_drugs import load_drugs
    drugs, _, digest = load_drugs(args.project, ["CCLE", "gCSI", "CTRPv2", "PRISM"])
    info = json.loads(args.snapshot_info.read_text())
    model_path = Path(info["snapshot"])
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, trust_remote_code=True)
    model = AutoModel.from_pretrained(model_path, local_files_only=True, trust_remote_code=True,
                                      use_safetensors=True, deterministic_eval=True).eval()
    limit = min(tokenizer.model_max_length, model.config.max_position_embeddings)
    sequences = tokenizer(drugs.smiles.tolist(), return_special_tokens_mask=True,
                          truncation=False, verbose=False)
    chunks = []
    multichunk = 0
    for j, (ids, spec) in enumerate(zip(sequences["input_ids"], sequences["special_tokens_mask"], strict=True)):
        if len(ids) <= limit:
            chunks.append((j, ids, spec))
        else:
            multichunk += 1
            if not (spec[0] and spec[-1] and sum(spec) == 2):
                raise ValueError("Unexpected special tokens in a long SMILES.")
            for start_i in range(1, len(ids) - 1, limit - 2):
                body = ids[start_i:min(start_i + limit - 2, len(ids) - 1)]
                chunks.append((j, [ids[0], *body, ids[-1]], [1, *([0] * len(body)), 1]))
    # Similar lengths travel together to avoid padding every molecule to the longest.
    chunks.sort(key=lambda row: len(row[1]))
    sums = np.zeros((len(drugs), model.config.hidden_size), dtype=np.float32)
    sizes = np.zeros(len(drugs), dtype=np.int32)
    for start_i in range(0, len(chunks), 32):
        pack = chunks[start_i:start_i + 32]
        padded = tokenizer.pad({"input_ids": [row[1] for row in pack], "special_tokens_mask": [row[2] for row in pack]},
                               return_tensors="pt")
        valid = padded.attention_mask.bool() & ~padded.pop("special_tokens_mask").bool()
        hidden = model(**padded).last_hidden_state
        features = (hidden * valid.unsqueeze(-1)).sum(dim=1).numpy()
        np.add.at(sums, [x[0] for x in pack], features)
        np.add.at(sizes, [x[0] for x in pack], valid.sum(dim=1).numpy())
        if start_i % 512 == 0:
            print(f"MoLFormer: encoded {min(start_i+32,len(chunks))}/{len(chunks)} sequences.", flush=True)
    if (sizes == 0).any() or not np.isfinite(sums).all():
        raise ValueError("Empty or nonfinite model representation.")
    args.output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(args.output / "molformer_embeddings.npz",
                        drug_id=drugs.drug_id.to_numpy(dtype=str), embedding=(sums / sizes[:, None]).astype(np.float32))
    report = {"model": info["model"], "revision": info["revision"], "aac_sha256": digest,
              "shape": list(sums.shape), "native_token_limit": limit, "long_smiles_chunked": multichunk,
              "unknown_token_drugs": sum(tokenizer.unk_token_id in row for row in sequences["input_ids"]),
              "pooling": "mean non-special token states, token-weighted across chunks",
              "seconds": round(perf_counter() - start, 2)}
    (args.output / "run.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report, flush=True)


if __name__ == "__main__":
    main()
