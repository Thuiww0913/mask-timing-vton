"""Recompute reported results from matched numeric inputs, then check archived cells."""
from collections import defaultdict
import argparse

from pathlib import Path
import csv
import sys

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
for _p in (str(ROOT), str(SCRIPT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from src.stats_bootstrap import (stratified_paired_bootstrap, paired_joint_counts,
                                 fixed_random_draw_mask)


def load(name):
    with (ROOT / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def check(ok, label):
    if not ok:
        raise ValueError("Mismatch: " + label)


def compare(actual, expected, label, decimals=9):
    if not np.isclose(actual, float(expected), atol=0.50001*10**(-decimals), rtol=0):
        raise ValueError(f"{label}: {actual} vs {expected}")


def cohort():
    rows = load("manifests/vitonhd_cohort.csv")
    check([int(v["row"]) for v in rows] == list(range(1, 2033)), "row order")
    g = np.array([v["group"] for v in rows])
    ranks = np.array([int(v["hash_rank"]) for v in rows])
    check(sorted(ranks) == list(range(1, 2033)), "hash ranks")
    bins = [np.flatnonzero(g == name) for name in ("shorten", "lengthen", "remaining")]
    check(list(map(len, bins)) == [331,334,1367], "population")
    bins = [b[np.argsort(ranks[b])] for b in bins]
    sub = np.concatenate([b[slice_] for slice_ in (slice(10), slice(10,100)) for b in bins])
    stored = load("manifests/vitonhd_stratified_300.csv")
    check([(int(v["position"]),int(v["row"]),v["group"]) for v in stored] ==
          [(j+1,i+1,g[i]) for j,i in enumerate(sub)], "subset")
    return g, np.argsort(ranks), sub


def scores(key):
    rows = load("measurements/" + key + ".csv")
    data = np.full((2032, 3), np.nan)
    ids = [int(v["row"])-1 for v in rows]
    check(len(ids)==len(set(ids)) and min(ids)>=0 and max(ids)<2032, key)
    if key.startswith("cat_inner_"):
        check(sorted(ids)==sorted(cohort()[2]), key+" subset")
    else:
        check(ids==list(range(2032)),key+" complete rows")
    for i, v in zip(ids, rows):
        data[i] = [float(v.get(k) or "nan") for k in ("lower_mae","sleeve_fraction","product_clip")]
    if not key.startswith("cat_inner_"):
        check(np.isfinite(data).sum(axis=0).tolist()==[1992,1756,2032],key+" supports")
    data[:,1] *= 100
    return data


def weighted(g, x):
    return np.array([331,334,1367]) @ np.stack([
        np.nanmean(x[g==group],axis=0) for group in ("shorten","lengthen","remaining")
    ]) / 2032


def timing():
    data=defaultdict(dict)
    for v in load("measurements/timing.csv"):
        data[v["system"],v["schedule"]][int(v["trial"])]=[float(v["seconds"]),float(v["peak_gib"])]
    for row in load("results/runtime_memory_rtx4090d.csv"):
        system,schedule=row["system"],row["schedule"]
        def series(k):
            trial=data[system,k]
            check(sorted(trial)==list(range(5,25)),k+" trials")
            return np.array([trial[i] for i in sorted(trial)])
        x,o=series(schedule),series("Original")
        fn={"mean":np.mean,"median":np.median}[row["summary"]]
        for values,keys in [(x,("latency_s","peak_memory_gib")),
                            (x-o,("delta_latency_s","delta_memory_gib")),
                            ((x/o-1)*100,("paired_pct_latency","paired_pct_memory"))]:
            for value,key in zip(fn(values,axis=0),keys):
                compare(value,row[key],system+" "+schedule+" "+key)
        if schedule=="Early" and row["summary"]=="mean":
            print(system,"paired latency increase (%)",fn((x/o-1)*100,axis=0)[0])



GROUPS = ("shorten", "lengthen", "remaining")
SYSTEMS = {"IDM-VTON": "idm", "CatVTON": "cat"}
METRICS = ("lower_mae", "sleeve_pp", "product_clip")
AUTO = {"IDM-VTON": "Auto (tag-free)", "CatVTON": "Auto-Lengthening"}


def triggers():
    """Replay the input-only classifier from counts and two cosine scores."""
    rows = load("measurements/visual.csv")
    check([int(r["row"]) for r in rows] == list(range(1,2033)), "visual order")
    def longer(r, key):
        a,b = float(r[key+"_cos_long"]),float(r[key+"_cos_other"])
        check(np.isfinite([a,b]).all() and a != b, "cosines")
        return a > b
    src, tgt = [], []
    for r in rows:
        n, d = int(r["upper"]), int(r["support"])
        check(0 <= n <= d, "arm support")
        src.append(2*n >= d if d else longer(r,"source"))
        tgt.append(longer(r,"target"))
    return np.array(src), np.array(tgt)


def gates(g):
    src,tgt = triggers()
    result = {}
    for model, mask in [("IDM-VTON", src != tgt), ("CatVTON", ~src & tgt)]:
        result[model] = {"Tag": g != "remaining", AUTO[model]:mask}
        counts = [int(mask.sum())]
        if model == "CatVTON":
            result[model]["Lengthening-only"] = g == "lengthen"
            counts.append(int((g=="lengthen").sum()))
        for m in counts:
            result[model][f"Draw {m}"] = fixed_random_draw_mask(len(g),m)
    return result


def get_arms(g):
    bank = {}
    for model,masks in gates(g).items():
        labels = ["Original","Early","Late","Inner early","Inner late"]
        if model == "IDM-VTON":
            labels.append("Middle")
        arms = {k:scores(SYSTEMS[model]+"_"+k.lower().replace(" ","_")) for k in labels}
        for key, mask in masks.items():
            arms[key] = np.where(mask[:,None],arms["Early"],arms["Original"])
        bank[model] = arms
    return bank


def verify(row, **values):
    for key,value in values.items():
        compare(value,row[key],str(row)+" "+key)


def confusion(g):
    data = load("measurements/binary_labels.csv")
    ids = np.array([int(v["row"])-1 for v in data])
    known = np.array([int(v["incomplete"])==0 for v in load("manifests/vitonhd_cohort.csv")])
    check(np.array_equal(np.flatnonzero(known),ids), "complete tags")
    s,t = (np.array([bool(int(v[k])) for v in data]) for k in ("source_long","target_long"))
    a,b = [v[ids] for v in triggers()]
    tasks = {"source_long_sleeve":(s,a),"target_long_sleeve":(t,b),
             "idm_binary_trigger":(s!=t,a!=b),"cat_binary_trigger":(~s&t,~a&b),
             "idm_vs_strict_tag_policy":(g[ids]!="remaining",a!=b),
             "cat_vs_strict_lengthening_policy":(g[ids]=="lengthen",~a&b)}
    for row in load("results/auto_trigger_confusion_1723.csv"):
        truth,pred = tasks[row["task"]]
        tp,fp,fn,tn = [x.sum() for x in (truth&pred, ~truth&pred, truth&~pred, ~truth&~pred)]
        verify(row,n=len(ids),tp=tp,fp=fp,fn=fn,tn=tn,accuracy=(tp+tn)/len(ids),
               precision=tp/(tp+fp),recall=tp/(tp+fn),f1=2*tp/(2*tp+fp+fn))
    return known


def tables(g, order, sub, bank):
    results = defaultdict(list)
    for row in load("results/table1_paired_changes.csv"):
        model, label = row["system"],row["contrast"]
        i,j = label.split(" - ")
        a,b = bank[model][i],bank[model][j]
        ids = np.arange(len(g)) if model=="IDM-VTON" else order
        if model=="CatVTON" and i=="Inner early":
            ids = sub
        verify(row,n_requests=len(ids))
        out = dict(system=model,contrast=label,n_requests=len(ids))
        for k,keys in enumerate([("lower_mae_x1000","lower_mae_ci_lo_x1000","lower_mae_ci_hi_x1000"),
                                 ("sleeve_pp","sleeve_ci_lo_pp","sleeve_ci_hi_pp")]):
            r = stratified_paired_bootstrap(g[ids],a[ids,k],b[ids,k],
                    seed=12032026 if model=="IDM-VTON" else 18122026)["weighted"]
            for col, val in zip(keys,(r.delta,r.ci_lo,r.ci_hi)):
                out[col] = val*(1000 if k==0 else 1)
                compare(out[col],row[col],model+" "+label+" "+col,2)
        results["table1"].append(out)

    for row in load("results/table2_joint_outcomes.csv"):
        arms = bank[row["system"]]
        d = arms["Early"]-arms["Late"]
        values = paired_joint_counts(d[:,0],d[:,1])
        verify(row,**values)
        results["table2"].append(dict(system=row["system"],**values))
        print(row["system"], "lower MAE improved", int((d[:,0]<0).sum()), "/", np.isfinite(d[:,0]).sum())
    for row in load("results/table3_product_distribution.csv"):
        x = bank[row["system"]][row["schedule"]][:,2]
        verify(row,n=len(x),clip_mean=x.mean())
        results["table3_clip"].append(dict(system=row["system"],schedule=row["schedule"],clip_mean=x.mean()))
    masks = gates(g)
    for row in load("results/table4_selective_policies.csv"):
        model,rule = row["system"],row["rule"]
        arms = bank[model]
        if rule.startswith("Uniform"):
            m = int(rule.split("=")[1][:-1])
            delta = weighted(g,arms["Early"]-arms["Original"])*m/len(g)
        else:
            name = rule.replace("Always Early","Early")
            if rule.startswith("Draw"):
                name = "Draw " + rule.split("=")[1][:-1]
            m = len(g) if name=="Early" else int(masks[model][name].sum())
            delta = weighted(g,arms[name]-arms["Original"])
        verify(row,m_early=m,n_total=len(g))
        compare(delta[0],row["delta_lower_mae"],model+" "+rule,5)
        compare(delta[1],row["delta_sleeve_pp"],model+" "+rule,2)
        results["table4"].append(dict(system=model,rule=rule,m_early=m,
                                      delta_lower_mae=delta[0],delta_sleeve_pp=delta[1]))
    check([len(results[k]) for k in ("table1","table2","table3_clip","table4")]==[8,2,17,15],"tables")
    arms = bank["IDM-VTON"]
    d = arms["Early"]-arms["Original"]
    retained = weighted(g,arms["Tag"]-arms["Original"])/weighted(g,d)
    print("IDM-VTON Tag retained %.2f%% sleeve gain and removed %.2f%% extra MAE" %
          (100*retained[1],100*(1-retained[0])))
    for name in ("Tag", AUTO["IDM-VTON"]):
        print(name, "sleeve change on strict transitions (pp)",
              (arms[name]-arms["Original"])[g!="remaining",1].mean())
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,help="New directory for unrounded CPU estimates")
    parser.add_argument("--extended",action="store_true",help="Include diagnostics, sweeps and Dress Code")
    args = parser.parse_args()
    g, order, sub = cohort()
    bank = get_arms(g)
    known = confusion(g)
    results = tables(g,order,sub,bank)
    timing()
    if args.extended:
        from diagnostics import run
        run(g,sub,bank,known)
    if args.out:
        args.out.mkdir(parents=True,exist_ok=False)
        for key,records in results.items():
            with (args.out/(key+".csv")).open("x",newline="") as f:
                writer = csv.DictWriter(f,fieldnames=list(records[0]))
                writer.writeheader()
                writer.writerows(records)
    print("Tables 1, 2, 4 and all 17 Table 3 CLIP means passed. FID/KID require separate features.")


if __name__=="__main__":
    main()
