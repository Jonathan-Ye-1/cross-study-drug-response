"""Locally train Qwen3-1.7B on the frozen GDSC2 integer AAC task."""
import argparse
import fcntl
import json
from pathlib import Path
import sys
from time import perf_counter

import pandas as pd
import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoTokenizer, DataCollatorForSeq2Seq, Trainer, TrainerCallback, TrainingArguments, set_seed

MODEL = "Qwen/Qwen3-1.7B"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=2)
    args = parser.parse_args()
    if args.batch_size not in (1,2,4,8):
        parser.error("Training microbatch size must divide eight.")
    project=args.project.resolve()
    output=args.output.resolve()
    output.mkdir(parents=True,exist_ok=True)
    sys.path.insert(0,str(project))
    import run_aac_ccle as source_runner
    from run_aac_gcsi import load_test
    if not torch.backends.mps.is_available():
        raise RuntimeError("Local Apple MPS is required.")
    torch.ones(1,device="mps",dtype=torch.bfloat16).item()
    save=source_runner.save_json
    snapshot=args.snapshot.resolve()
    revision=snapshot.name
    if len(revision)!=40 or any(c not in "0123456789abcdef" for c in revision):
        raise ValueError("The Qwen snapshot must have an exact commit revision.")
    started=perf_counter()
    with (output/".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (output/"run.json").exists():
            print("Qwen already complete.",flush=True)
            return
        print(f"Qwen {revision} on Apple MPS.",flush=True)
        # The existing gCSI loader validates the frozen data against the previous TxGemma manifest.
        gcsi, _, gmeta=load_test(project)
        source, ccle, spec=source_runner.load_partitions(project)
        train=source.query('partition=="train"')
        valid=source.query('partition=="validation"')
        targets={"CCLE":ccle.query('partition=="test"'),"gCSI":gcsi}
        tokenizer=AutoTokenizer.from_pretrained(snapshot,local_files_only=True)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token=tokenizer.eos_token
        tokenizer.padding_side="right"
        batch=args.batch_size
        total=len(train)//8
        metadata={**spec,"model":MODEL,"revision":revision,"prompt_mode":"raw plain text; no thinking template",
                  "runner_sha256":source_runner.sha256(Path(__file__)),"device":"mps",
                  "micro_batch_size":batch,"effective_batch_size":8,"gradient_accumulation_steps":8//batch,
                  "target_manifest_sha256":{"CCLE":spec["target_manifest_sha256"],"gCSI":gmeta["target_manifest_sha256"]},
                  "external_test_records":{study:len(rows) for study,rows in targets.items()}}
        cfg=output/"run_config.json"
        if cfg.exists() and json.loads(cfg.read_text())!=metadata:
            raise ValueError("Resume configuration changed.")
        save(cfg,metadata)
        adapter=output/"adapter"
        if not (adapter/"adapter_model.safetensors").is_file():
            print("Tokenizing frozen GDSC2 train and validation.",flush=True)
            t=source_runner.encode_source(train,tokenizer)
            v=source_runner.encode_source(valid,tokenizer)
            set_seed(42)
            model=source_runner.load_model(snapshot)
            model.config.use_cache=False
            model=get_peft_model(model,LoraConfig(task_type="CAUSAL_LM",r=8,lora_alpha=16,lora_dropout=.05,
                                                  target_modules=source_runner.LORA_TARGETS),revision=revision)
            ckpt=source_runner.latest_checkpoint(output/"checkpoints")
            class Progress(TrainerCallback):
                def on_train_begin(self,args,state,control,**kw):
                    self.start=perf_counter()
                    self.initial=state.global_step
                    print(f"Training {total} steps, resumed at {self.initial}.",flush=True)
                def on_step_end(self,args,state,control,**kw):
                    n=state.global_step
                    count=n-self.initial
                    if count in (1,4,8) or n%25==0:
                        torch.mps.synchronize()
                        sec=(perf_counter()-self.start)/max(1,count)
                        row={"state":"training","steps":n,"total_steps":total,
                             "seconds_per_step":round(sec,3),"estimated_train_hours_left":round(sec*(total-n)/3600,2)}
                        save(output/"progress.json",row)
                        print(json.dumps(row),flush=True)
                    if n==25 or n==total:
                        control.should_save=True
                    return control
                def on_evaluate(self,args,state,control,metrics=None,**kw):
                    print("Source validation",metrics,flush=True)
            trainer=Trainer(model=model,train_dataset=t,eval_dataset=v,
                            data_collator=DataCollatorForSeq2Seq(tokenizer,label_pad_token_id=-100,pad_to_multiple_of=16),
                            callbacks=[Progress()],
                            args=TrainingArguments(output_dir=str(output/"checkpoints"),learning_rate=5e-5,
                                num_train_epochs=1,per_device_train_batch_size=batch,per_device_eval_batch_size=1,
                                gradient_accumulation_steps=8//batch,gradient_checkpointing=True,
                                gradient_checkpointing_kwargs={"use_reentrant":False},optim="adamw_torch",
                                eval_strategy="epoch",prediction_loss_only=True,save_strategy="steps",save_steps=250,
                                save_total_limit=3,label_names=["labels"],logging_steps=50,logging_first_step=True,
                                report_to="none",seed=42,dataloader_pin_memory=False,disable_tqdm=True))
            save(output/"progress.json",{"state":"training","steps":int(Path(ckpt).name.split("-")[-1]) if ckpt else 0,
                                         "total_steps":total})
            trainer.train(resume_from_checkpoint=ckpt)
            if trainer.state.global_step!=total:
                raise ValueError("Training stopped before its planned number of steps.")
            pending=output/"adapter.pending"
            trainer.save_model(str(pending))
            tokenizer.save_pretrained(pending)
            save(output/"training.json",{"optimizer_steps":trainer.state.global_step,"history":trainer.state.log_history})
            pending.rename(adapter)
            del trainer, model, t, v
            torch.mps.empty_cache()
        save(output/"progress.json",{"state":"predicting","steps":total,"total_steps":total})
        tokenizer.padding_side="left"
        model=PeftModel.from_pretrained(source_runner.load_model(snapshot),adapter,is_trainable=False).eval()
        coverage={}
        for name,rows in targets.items():
            jsonl=output/f"qwen_{name}_test.jsonl"
            coverage[name]=source_runner.predict(model,tokenizer,rows,jsonl)
            pred=pd.read_json(jsonl,lines=True)
            if list(pred.record_id)!=list(rows.record_id):
                raise ValueError("Prediction record order differs from the frozen roster.")
            temporary=output/f"qwen_{name}_test.pending"
            pred[["record_id","prediction"]].to_csv(temporary,index=False)
            temporary.replace(output/f"qwen_{name}_test.csv")
        save(output/"run.json",{**metadata,"training":json.loads((output/"training.json").read_text()),
                                "prediction_coverage":coverage,"seconds_current_session":round(perf_counter()-started,2)})
        save(output/"progress.json",{"state":"complete","steps":total,"total_steps":total,"coverage":coverage})
        print("Qwen training and CCLE/gCSI predictions completed.",flush=True)

if __name__=="__main__":
    main()
