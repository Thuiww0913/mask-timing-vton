"""Independent numerical checks of the supporting experiments."""
from pathlib import Path
import sys
import numpy as np

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from recompute import (AUTO, GROUPS, METRICS, SYSTEMS, check, gates, load,
                       stratified_paired_bootstrap, verify, weighted)


def visual_checks(g, bank, known):
    masks = gates(g)
    stats = {}
    for row in load("results/auto_trigger_paired_2032.csv"):
        model,ref = row["system"],row["reference_policy"]
        mask = masks[model][AUTO[model]]
        j = METRICS.index(row["metric"])
        key = (model,ref,j)
        if key not in stats:
            arms = bank[model]
            x = arms[AUTO[model]]
            y = {"Original":arms["Original"],"Draw":arms[f"Draw {mask.sum()}"],
                 "Uniform":arms["Original"]+mask.mean()*(arms["Early"]-arms["Original"])}[ref]
            stats[key] = stratified_paired_bootstrap(g,x[:,j],y[:,j],seed=12032026 if j==2 else 18122026)
        group = row["stratum"]
        r = stats[key][group]
        use = g==group if group!="weighted" else np.ones(len(g),bool)
        verify(row,n=r.n,absolute=r.mean_first,delta=r.delta,ci_lo=r.ci_lo,ci_hi=r.ci_hi,
               triggered=mask[use].sum(),population=use.sum())
    for row in load("results/auto_trigger_untagged_309.csv"):
        model,j = row["system"],METRICS.index(row["metric"])
        d = (bank[model][AUTO[model]]-bank[model]["Original"])[~known,j]
        verify(row,population=(~known).sum(),triggered=masks[model][AUTO[model]][~known].sum(),
               n=np.isfinite(d).sum(),delta_vs_original=np.nanmean(d))
    print("Visual policies, paired intervals and incomplete labels passed.")


def product(g,bank):
    # Product intervals alternate strata within each batch of 200 replicates.
    blocks = [np.flatnonzero(g==label) for label in GROUPS]
    def check_pair(row,d):
        rng = np.random.default_rng(12032026)
        boot = np.concatenate([sum(rng.choice(d[b],(200,len(b))).sum(1) for b in blocks)/len(g)
                               for _ in range(25)])
        lo,hi = np.percentile(boot,[2.5,97.5])
        verify(row,n=len(d),mean=d.mean(),median=np.median(d),ci_lo=lo,ci_hi=hi)
    for row in load("results/paired_product_clip_2032.csv"):
        arms = bank[row["system"]]
        d = (arms[row["first_schedule"]]-arms[row["second_schedule"]])[:,2]
        check_pair(row,d)
        verify(row,**{label+"_mean":d[g==label].mean() for label in GROUPS})
    for row in load("results/cross_model_clip.csv"):
        a,b = row["contrast"].split(" - ")
        x,y = [bank[row[k]] for k in ("first_system","second_system")]
        check_pair(row,((x[a]-x[b])-(y[a]-y[b]))[:,2])
    print("Paired product similarities and cross-model intervals passed.")


def dresscode(bank):
    rows = load("measurements/dresscode.csv")
    check([int(v["position"]) for v in rows]==list(range(1,301)),"Dress Code order")
    arms = {label:np.array([[float(r[k+"_"+m] or "nan") for m in ("mae","clip")] for r in rows])
            for k,label in zip("OEL",("Original","Early","Late"))}
    for row in load("results/dresscode_300_paired.csv"):
        d = arms[row["first_schedule"]]-arms[row["second_schedule"]]
        j = ("lower","clip").index(row["metric"])
        x = d[np.isfinite(d[:,j]),j]
        rng = np.random.default_rng(12032026)
        boot = rng.choice(x,(5000,len(x))).mean(1)
        lo,hi = np.percentile(boot,[2.5,97.5])
        count = (x<0 if j==0 else x>0).sum()
        verify(row,n=len(x),mean=x.mean(),median=np.median(x),improved_count=count,
               improved_rate=count/len(x),ci_lo=lo,ci_hi=hi,
               joint_lower_gain_and_clip_drop=(d<0).all(1).sum(),joint_n=np.isfinite(d).all(1).sum())
    for row in load("results/preservation_product_conflict.csv"):
        chosen = bank["CatVTON"] if row["dataset"]=="VITON-HD" else arms
        d = (chosen["Early"]-chosen["Late"])[:,[0,-1]]
        verify(row,eligible=np.isfinite(d).all(1).sum(),lower_improved=(d[:,0]<0).sum(),
               lower_improved_clip_decreased=(d<0).all(1).sum())
    print("Dress Code and preservation/product joint counts passed.")


def sweeps(g,sub,bank):
    groups = g[sub]
    for model,prefix in SYSTEMS.items():
        cat = prefix=="cat"
        rows = load(f"measurements/{prefix}_sweep.csv")
        raw = {}
        for v in rows:
            key = int(v["start"]),int(v["duration"]),int(v["seed"])
            raw.setdefault(key,{})[int(v["position"])] = [
                float(v.get(k) or "nan") for k in ("lower_mae","sleeve_fraction","product_clip")]
        check(len(rows)==len(raw)*300==(4800 if cat else 9000),"sweep keys")
        def points(a,k,s=42):
            y = raw[max(a,1),k,s]
            data = np.array([y[i] for i in range(1,301)])
            data[:,1] *= 100
            return data
        schedules = {"Original":(1,0),"Early":(1,17 if cat else 10),
                     "Late":(34,17) if cat else (21,10)}
        for label,window in schedules.items():
            n = 3 if cat else 2
            check(np.allclose(points(*window)[:,:n],bank[model][label][sub,:n],
                              atol=1e-6,rtol=0,equal_nan=True),model+" subset "+label)
        cache = {}
        for row in load(f"results/{prefix}vton_timing_curves_300.csv" if cat else "results/idm_timing_curves_300.csv"):
            a,k = int(row["start_step"]),int(row["duration_steps"])
            j = METRICS.index(row["metric"])
            if (a,k,j) not in cache:
                seeds = [42] if cat else [42,43,44]
                x = np.mean([points(a,k,s)[:,j] for s in seeds],axis=0)
                y = np.mean([points(1,0,s)[:,j] for s in seeds],axis=0)
                cache[a,k,j] = stratified_paired_bootstrap(groups,x,y,seed=12032026 if j==2 else 18122026)
            r = cache[a,k,j][row["stratum"]]
            verify(row,n=r.n,delta_vs_original=r.delta)
            if cat:
                verify(row,absolute=r.mean_first,ci_lo=r.ci_lo,ci_hi=r.ci_hi)
        if not cat:
            continue
        def series(label):
            if label=="Lengthening-only":
                return np.where((groups=="lengthen")[:,None,None],series("Early"),series("Original"))
            return np.stack([points(*schedules[label],s) for s in (42,43,44)],axis=1)
        for row in load("results/catvton_3seed_300.csv"):
            j = ("lower","sleeve","clip").index(row["metric"])
            d = (series(row["first_schedule"])-series(row["second_schedule"]))[:,:,j]
            if j==1:
                d /= 100  # The three-seed CSV stores fractions, unlike the curve CSV.
            d[~np.isfinite(d).all(1)] = np.nan
            group = row["stratum"]
            r = stratified_paired_bootstrap(groups,d.mean(1),np.zeros(len(d)),seed=12032026)[group]
            avg = weighted(groups,d) if group=="weighted" else np.nanmean(d[groups==group],axis=0)
            verify(row,n=r.n,mean_3seed=r.delta,ci_lo=r.ci_lo,ci_hi=r.ci_hi,
                   seed42=avg[0],seed43=avg[1],seed44=avg[2])
    print("Both 300-request sweeps and three-seed CatVTON intervals passed.")


def localization(g,sub,bank):
    data = {}
    for row in load("measurements/regions.csv"):
        key = row["system"],row["region"]
        pixels = int(row["pixels"])
        if pixels:
            vals = [int(row[k]) for k in ("early_original","early_full","late_original","late_full","original_full")]
            data.setdefault(key,{})[int(row["row"])-1] = np.array(vals)/(pixels*3*255)
    for row in load("results/waistband_localization_296.csv"):
        model,region,group = row["system"],row["region"],row["group"]
        ids = sub if group=="all" else sub[g[sub]==group]
        k = 0 if row["schedule"]=="Early" else 2
        area = data[model,region]
        o,f,ref = np.array([area[i][[k,k+1,4]] for i in ids if i in area]).T
        verify(row,enrolled=len(ids),valid=len(o),missing=len(ids)-len(o),
               median_dist_to_original=np.median(o),median_dist_to_full=np.median(f),
               median_dist_original_vs_full=np.median(ref),median_diff_dO_minus_dR=np.median(o-f),
               nearer_original=sum(o<f),nearer_full=sum(o>f),ties=sum(o==f))
        if row["joint_valid"]:
            other = data[model,"added_lower_A"]
            joint = [i for i in ids if i in area and i in other]
            both = sum(area[i][k]>area[i][k+1] and other[i][k]<other[i][k+1] for i in joint)
            verify(row,joint_valid=len(joint),waist_near_full_and_added_near_original=both,
                   joint_rate=both/len(joint))
    for row in load("results/waist_grouped_clip_296.csv"):
        model = row["system"]
        arms = bank[model]
        full = row["waist_nearer_reference"]=="Full"
        ids = [i for i,x in data[model,"waist_inside_O"].items() if (x[0]>x[1])==full]
        x,y = [(arms["Early"]-arms[v])[ids,2] for v in ("Original","Late")]
        verify(row,n=len(ids),early_minus_original_mean=x.mean(),early_minus_original_median=np.median(x),
               early_minus_late_mean=y.mean(),early_minus_late_median=np.median(y))
    # Resample paired binary outcomes jointly within the three strata.
    a,b = (data[model,"waist_inside_O"] for model in ("IDM-VTON","CatVTON"))
    check(a.keys()==b.keys(), "paired spatial supports")
    cells = np.zeros((3,4),dtype=int)
    for i in a:
        # Both closer to Full, Cat only, IDM only, neither.
        cell = int(a[i][0]<=a[i][1])+2*int(b[i][0]<=b[i][1])
        cells[GROUPS.index(g[i]),cell] += 1
    check(cells.sum(0).tolist()==[79,136,17,64],"spatial counts")
    rng = np.random.default_rng(18122026)
    draws = np.stack([rng.multinomial(c.sum(),c/c.sum(),size=20000) for c in cells])
    sample = (draws[:,:,1]-draws[:,:,2]).sum(0)*100/cells.sum()
    ci = np.percentile(sample,[2.5,97.5])
    check(np.round(ci,1).tolist()==[33.4,47.0],"paired spatial interval")
    print("Waist nearer Full, Cat minus IDM (pp)",round(100*(136-17)/cells.sum(),1),ci)


def run(g,sub,bank,known):
    visual_checks(g,bank,known)
    product(g,bank)
    dresscode(bank)
    sweeps(g,sub,bank)
    localization(g,sub,bank)
