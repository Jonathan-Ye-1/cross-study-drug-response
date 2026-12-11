"""Train a direct numeric AAC output on GDSC2 and predict frozen external records."""
import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from peft import LoraConfig, get_peft_model
from torch import nn
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--prediction-batch-size", type=int, default=8)
    args = parser.parse_args()
    if args.batch_size not in (1, 2, 4, 8) or args.prediction_batch_size < 1:
        parser.error("Pick a divisor of eight for training batch size and a positive inference batch size.")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(args.project.resolve()))
    from run_aac_ccle import MODEL, REVISION, LORA_TARGETS, MAX_LENGTH, load_partitions, prompt, save_json, sha256

    train_size = 68064
    effective_batch = 8
    batch_size = args.batch_size
    steps = train_size // effective_batch
    seed = 42
    if not torch.backends.mps.is_available():
        raise RuntimeError("Apple GPU is unavailable.")
    device = torch.device("mps")
    torch.manual_seed(seed)
    torch.mps.manual_seed(seed)
    started = perf_counter()
    print("Loading GDSC2 and the frozen CCLE/gCSI manifests.", flush=True)
    source, ccle, lineage = load_partitions(args.project)
    manifest_path = args.project / "splits/candidate_aac/target_split_gCSI.csv"
    gcsi_manifest = pd.read_csv(manifest_path).query('partition == "test"')
    table = args.project / "data/exp2_aac.csv.gz"
    gcsi_features = pd.concat([
        rows.loc[rows.dataset.eq("gCSI"), ["record_id","cell_id","smiles","cell_description"]]
        for rows in pd.read_csv(table, usecols=["record_id","dataset","cell_id","smiles","cell_description"], chunksize=100000)
    ])
    gcsi = gcsi_manifest[["record_id","cell_id"]].merge(gcsi_features,on=["record_id","cell_id"],how="left",validate="one_to_one")
    train = source.query('partition == "train"').reset_index(drop=True)
    val = source.query('partition == "validation"').reset_index(drop=True)
    targets = {"CCLE": ccle.query('partition == "test"').reset_index(drop=True), "gCSI": gcsi}
    if len(gcsi)!=11192 or gcsi[["smiles","cell_description"]].isna().any().any():
        raise ValueError("Incomplete original gCSI test roster.")
    if len(train)!=train_size:
        raise ValueError("Incorrect GDSC2 train size.")

    snapshot = Path.home()/".cache/huggingface/hub/models--google--txgemma-2b-predict/snapshots"/REVISION
    tokenizer = AutoTokenizer.from_pretrained(snapshot,local_files_only=True)
    tokenizer.padding_side = "right"
    model = AutoModel.from_pretrained(snapshot,local_files_only=True,dtype=torch.bfloat16,
                                      attn_implementation="eager",use_safetensors=True).to(device)
    model.config.use_cache = False
    model = get_peft_model(model,LoraConfig(task_type="FEATURE_EXTRACTION",r=8,lora_alpha=16,lora_dropout=0.05,
                                            target_modules=LORA_TARGETS))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
    head = nn.Linear(model.config.hidden_size,1).to(device)
    trainable = {name: p for name,p in model.named_parameters() if p.requires_grad}
    lr = 5e-5
    optimizer = torch.optim.AdamW([*trainable.values(), *head.parameters()],lr=lr)
    scheduler = get_linear_schedule_with_warmup(optimizer,num_warmup_steps=0,num_training_steps=steps)
    order = np.random.default_rng(seed).permutation(len(train))
    checkpoint = output / "checkpoint.pt"
    first_step = 0
    if checkpoint.exists():
        saved = torch.load(checkpoint,map_location="cpu",weights_only=True)
        if saved["batch_size"] != batch_size or saved["table_sha256"] != lineage["table_sha256"]:
            raise ValueError("Resume requires the same batch size and source data.")
        if set(saved["adapter"]) != set(trainable):
            raise ValueError("Checkpoint trainable names differ.")
        with torch.no_grad():
            for key,p in trainable.items():
                p.copy_(saved["adapter"][key])
        head.load_state_dict(saved["numeric_head"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        torch.set_rng_state(saved["torch_rng"])
        torch.mps.set_rng_state(saved["mps_rng"])
        first_step = saved["step"]
        del saved

    metadata = {"model":MODEL,"revision":REVISION,"mode":"direct_aac_scalar_lora_from_base",
                "prompt_inputs":"same prompt text as original generation run, with no decoded answer",
                "seed":seed,"micro_batch_size":batch_size,"effective_batch_size":effective_batch,
                "train_records":len(train),"validation_records":len(val),"epochs":1,"learning_rate":lr,
                "source_manifest_sha256":lineage["source_manifest_sha256"],"table_sha256":lineage["table_sha256"],
                "target_manifest_sha256":{"CCLE":lineage["target_manifest_sha256"],"gCSI":sha256(manifest_path)},
                "device":str(device),"loss":"MSE on scalar sigmoid output","optimizer_steps":steps,
                "trainable_lora_parameters":sum(x.numel() for x in trainable.values())}
    save_json(output/"run_config.json",metadata)

    def score(frame):
        batch = tokenizer([prompt(row) for row in frame.itertuples(index=False)],padding=True,
                          pad_to_multiple_of=16,return_tensors="pt").to(device)
        if batch.input_ids.shape[1] > MAX_LENGTH:
            raise ValueError("Unexpected long prompt.")
        hidden = model(**batch,return_dict=True,use_cache=False).last_hidden_state
        end = batch.attention_mask.sum(1)-1
        hidden = hidden[torch.arange(len(end),device=device),end].float()
        return head(hidden).flatten().sigmoid()

    def save_checkpoint(step):
        state = {"step":step,"batch_size":batch_size,"table_sha256":lineage["table_sha256"],
                 "adapter":{n:p.detach().cpu() for n,p in trainable.items()},
                 "numeric_head":{n:p.detach().cpu() for n,p in head.state_dict().items()},
                 "optimizer":optimizer.state_dict(),"scheduler":scheduler.state_dict(),
                 "torch_rng":torch.get_rng_state(),"mps_rng":torch.mps.get_rng_state().cpu()}
        pending = checkpoint.with_suffix(".pending")
        torch.save(state,pending)
        pending.replace(checkpoint)

    print(f"Training {len(train):,} records on {device}: batch {batch_size}, {steps:,} steps, resuming at {first_step}.",flush=True)
    save_json(output/"progress.json",{"state":"training","steps":first_step,"total_steps":steps})
    segment_start=perf_counter()
    model.train()
    head.train()
    since_start=0
    for step in range(first_step,steps):
        optimizer.zero_grad()
        indices=order[step*effective_batch:(step+1)*effective_batch]
        avg_loss=0
        for i in range(0,effective_batch,batch_size):
            batch=train.iloc[indices[i:i+batch_size]]
            actual=torch.tensor(batch.value.to_numpy(dtype=np.float32),device=device)
            loss=(score(batch)-actual).square().mean()
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite AAC loss.")
            (loss/(effective_batch//batch_size)).backward()
            avg_loss+=float(loss.detach())/(effective_batch//batch_size)
        optimizer.step()
        scheduler.step()
        done=step+1
        since_start+=1
        if done==1 or since_start in (1,4,8) or done%25==0 or done==steps:
            torch.mps.synchronize()
            seconds=perf_counter()-segment_start
            per_step=seconds/since_start
            progress={"state":"training","steps":done,"total_steps":steps,"loss":round(avg_loss,5),
                      "avg_seconds_per_step":round(per_step,2),
                      "estimated_train_hours_left":round(per_step*(steps-done)/3600,2),
                      "mps_driver_gib":round(torch.mps.driver_allocated_memory()/2**30,2)}
            save_json(output/"progress.json",progress)
            print(json.dumps(progress),flush=True)
        if done in (1,25) or done%250==0 or done==steps:
            save_checkpoint(done)

    model.eval()
    head.eval()
    @torch.inference_mode()
    def evaluate(frame, name):
        out=[]
        for start in range(0,len(frame),args.prediction_batch_size):
            out.append(score(frame.iloc[start:start+args.prediction_batch_size]).cpu().numpy())
            if start%(args.prediction_batch_size*250)==0:
                print(f"{name}: {start}/{len(frame)} records scored.",flush=True)
        estimates=np.concatenate(out)
        if not np.isfinite(estimates).all():
            raise ValueError("Nonfinite AAC prediction.")
        return estimates

    save_json(output/"progress.json",{"state":"predicting","steps":steps,"total_steps":steps})
    estimate=evaluate(val,"GDSC2 validation")
    validation={"mae":float(np.abs(estimate-val.value.to_numpy()).mean())}
    for name, frame in targets.items():
        pred=evaluate(frame,name)
        path=output/f"scalar_{name}_test.csv"
        pending=path.with_suffix(".pending")
        pd.DataFrame({"record_id":frame.record_id,"prediction":pred}).to_csv(pending,index=False)
        pending.replace(path)
    save_json(output/"progress.json",{"state":"complete","steps":steps,"source_validation":validation,
                                      "external_test_records":{k:len(v) for k,v in targets.items()},
                                      "elapsed_seconds_in_current_session":round(perf_counter()-started,2)})
    print("Training and CCLE/gCSI predictions complete.",flush=True)


if __name__ == "__main__":
    main()
