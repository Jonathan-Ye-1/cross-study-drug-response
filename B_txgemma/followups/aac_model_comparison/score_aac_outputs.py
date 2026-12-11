"""Compare scalar and generated AAC on frozen external test records."""
import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd


def choose_weights(values, k):
    cutoff = np.partition(values, len(values)-k)[len(values)-k]
    better, equal = values > cutoff, values == cutoff
    return better.astype(float) + equal * (k-better.sum())/equal.sum()


def tied_pairs(counts):
    values = np.asarray(counts,dtype=np.int64)
    return int((values*(values-1)//2).sum())


def metrics(y, p):
    k = int(np.ceil(.1*len(y)))
    recall = np.dot(choose_weights(y,k),choose_weights(p,k))/k
    yy, pp = pd.Series(y), pd.Series(p)
    rank = yy.rank().corr(pp.rank()) if len(y)>=3 and yy.nunique()>1 and pp.nunique()>1 else np.nan
    total = len(y)*(len(y)-1)//2 - tied_pairs(yy.value_counts())
    tied = tied_pairs(pp.value_counts()) - tied_pairs(pd.DataFrame({"y":y,"p":p}).value_counts())
    return {"drug_spearman":rank, "top10_recovery":recall,
            "within_drug_prediction_tie_rate":tied/total if total else np.nan, "mae":float(np.abs(y-p).mean())}


def read_prediction(path, manifest):
    f = pd.read_json(path,lines=True) if path.suffix==".jsonl" else pd.read_csv(path)
    f = f.set_index("record_id",verify_integrity=True)
    if set(f.index)!=set(manifest.index):
        raise ValueError(f"{path}: prediction IDs differ from test manifest.")
    if "status" in f:
        f = f.loc[f.status.isin(["ok","valid"])]
    p = pd.to_numeric(f.prediction,errors="raise")
    return p.loc[np.isfinite(p) & p.between(0,1)].reindex(manifest.index)


def interval(d):
    if len(d)<2:
        return (np.nan,np.nan)
    rng=np.random.default_rng(42)
    b=np.concatenate([rng.choice(d,(500,len(d)),replace=True).mean(1) for _ in range(20)])
    return np.quantile(b,[.025,.975])


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--project",required=True,type=Path)
    ap.add_argument("--output",required=True,type=Path)
    ap.add_argument("--qwen",type=Path)
    args=ap.parse_args()
    p=args.project
    scalar=p/"results/txgemma_scalar_aac_20261209"
    src_manifest=p/"splits/candidate_aac"
    out=args.output
    out.mkdir(parents=True,exist_ok=False)
    y=pd.read_csv(p/"data/exp2_aac.csv.gz",usecols=["record_id","value"]).set_index("record_id",verify_integrity=True)
    summaries,per_drug,comparisons=[],[],[]
    for study,count,old in [
        ("CCLE",9948,p/"results/gdsc2-ccle-aac-full/tuned_ccle_test.jsonl"),
        ("gCSI",11192,p/"results/gdsc2-gcsi-aac/tuned_gcsi_test.jsonl"),
    ]:
        cohort=pd.read_csv(src_manifest/f"target_split_{study}.csv").query('partition == "test"').set_index("record_id",verify_integrity=True)
        if len(cohort)!=count:
            raise ValueError(f"Unexpected {study} test count.")
        paths={"TxGemma_generation":old,"TxGemma_scalar":scalar/f"scalar_{study}_test.csv"}
        if args.qwen:
            paths["Qwen_generation"]=args.qwen/f"qwen_{study}_test.csv"
        for name,path in paths.items():
            cohort[name]=read_prediction(path,cohort)
        cohort["actual"]=y.value.loc[cohort.index]
        if not cohort.actual.between(0,1).all():
            raise ValueError("Missing or invalid test labels.")
        valid={name:int(cohort[name].notna().sum()) for name in paths}
        actual=cohort.dropna(subset=list(paths))
        if actual.empty:
            raise ValueError("No common valid test records.")
        rows=[]
        for name in paths:
            sub=[]
            for drug,g in actual.groupby("drug_id",sort=True):
                row={"study":study,"model":name,"drug_id":drug,"records":len(g),
                     **metrics(g.actual.to_numpy(),g[name].to_numpy())}
                rows.append(row);sub.append(row)
            grouped=pd.DataFrame(sub)
            summaries.append({"study":study,"model":name,"expected_records":count,"valid_records":valid[name],
                              "coverage":valid[name]/count,"matched_records":len(actual),
                              "scored_drugs_spearman":int(grouped.drug_spearman.notna().sum()),
                              "drug_spearman":grouped.drug_spearman.mean(),
                              "top10_recovery":grouped.top10_recovery.mean(),
                              "within_drug_prediction_tie_rate":grouped.within_drug_prediction_tie_rate.mean(),
                              "mae":float((actual[name]-actual.actual).abs().mean())})
        rd=pd.DataFrame(rows)
        per_drug.append(rd)
        for col in ("drug_spearman","top10_recovery","within_drug_prediction_tie_rate","mae"):
            wide=rd.pivot(index="drug_id",columns="model",values=col)
            for name in list(paths)[1:]:
                d=(wide[name]-wide["TxGemma_generation"]).dropna().to_numpy()
                low,high=interval(d)
                comparisons.append({"study":study,"metric":col,"model":name,"baseline":"TxGemma_generation",
                                    "paired_drugs":len(d),"mean_difference":d.mean(),"ci_low":low,"ci_high":high})
        incoming=paths[list(paths)[-1]]
        pd.read_csv(incoming).to_csv(out/f"{study}_predictions.csv",index=False)
    summary=pd.DataFrame(summaries)
    summary.to_csv(out/"comparison.csv",index=False,float_format="%.9g")
    pd.concat(per_drug,ignore_index=True).to_csv(out/"per_drug.csv",index=False,float_format="%.9g")
    pd.DataFrame(comparisons).to_csv(out/"paired_differences.csv",index=False,float_format="%.9g")
    config=(args.qwen/"run.json") if args.qwen else (scalar/"run_config.json")
    (out/"run_config.json").write_bytes(config.read_bytes())
    (out/"README.md").write_text(
        "Models share the same frozen test IDs and are scored on the shared valid records. "
        "MAE is averaged over records. Other metrics are averaged over drugs. "
        "Ties are identical predictions on cell pairs with different measured AAC within each drug. "
        "Top 10% chooses ceil(0.10 × cells) and uses fractional credit at tied cutoffs. "
        "Intervals resample drugs 10,000 times.\n"
    )
    runner=Path(__file__)
    archive=out/("B_Qwen_AAC_for_C.zip" if args.qwen else "B_TxGemma_scalar_AAC_for_C.zip")
    with ZipFile(archive,"w",compression=ZIP_DEFLATED) as z:
        for f in sorted(out.iterdir()):
            if f!=archive:
                z.write(f,f.name)
        z.write(runner,runner.name)
    with ZipFile(archive) as z:
        if z.testzip() is not None:
            raise ValueError("Handoff ZIP integrity check failed.")
    print(summary.round(5).to_string(index=False))


if __name__ == "__main__":
    main()
