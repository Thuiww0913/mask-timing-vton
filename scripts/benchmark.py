"""Generate or evaluate a range of authorized unpaired requests. No training."""
from pathlib import Path
import argparse
import csv
import os
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
for _p in (str(ROOT), str(SCRIPT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from src import benchmark, backbones, metrics, inference, visual_trigger
from src.schedules import IDMVTON_SCHEDULES, CATVTON_SCHEDULES
from verify_pairs import validate


def requests(root,dataset,subset=False):
    if dataset=="dresscode":
        if subset:
            raise ValueError("Dress Code already uses its 300-request split")
        pairs = validate(root/"test_pairs_unpaired.txt",dataset)
        return list(enumerate(pairs,1)),None
    path = root/"test_pairs.txt"
    selected = validate(path,dataset)
    full = sorted([line.split()[:2] for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()])
    ids = {x:i for i,(x,_) in enumerate(full,1)}
    tags = benchmark.metadata(root/"test/vitonhd_test_tagged.json")
    with (ROOT/"manifests/vitonhd_cohort.csv").open() as f:
        for row,(x,c) in zip(csv.DictReader(f),full,strict=True):
            group = visual_trigger.classify_transition_group(tags.get(x,("",None))[1],tags.get(c,("",None))[1])
            if group!=row["group"]:
                raise ValueError("Tag mismatch on row "+row["row"])
    return [(ids[x],(x,c)) for x,c in (selected if subset else full)],tags


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task",choices=["generate","score","trigger"])
    p.add_argument("dataset",choices=["vitonhd","dresscode"])
    p.add_argument("data",type=Path)
    p.add_argument("work",type=Path,help="Private output root outside the repository")
    p.add_argument("--model",choices=["idm","cat"])
    p.add_argument("--schedule",default="Original")
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--subset",action="store_true",help="VITON-HD stratified 300 in run order")
    p.add_argument("--start",type=int,default=1,help="One-based position in the selected list")
    p.add_argument("--limit",type=int,default=1,help="Use 0 for all remaining requests")
    for key in ("upstream","weights","atr","clip"):
        p.add_argument("--"+key,type=Path)
    p.add_argument("--product",type=str,help="HuggingFace CLIP model ID/dir or archived .ckpt path")
    args = p.parse_args()
    dress = args.dataset=="dresscode"
    if args.work.resolve().is_relative_to(ROOT):
        p.error("Keep benchmark outputs outside the repository")
    if args.task!="trigger" and not args.model:
        p.error("Supply --model for generation or scoring")
    if dress and (args.model!="cat" or args.task=="trigger" or args.schedule not in ("Original","Early","Late")):
        p.error("Dress Code supports CatVTON Original, Early and Late")
    if args.task!="trigger":
        valid = IDMVTON_SCHEDULES if args.model=="idm" else CATVTON_SCHEDULES
        if args.schedule not in valid:
            p.error("Unknown schedule. Available names: "+", ".join(valid))
    pairs,tags = requests(args.data,args.dataset,args.subset)
    if not 1<=args.start<=len(pairs) or args.limit<0:
        p.error("Invalid request range")
    pairs = pairs[args.start-1:][:args.limit or None]
    folder = args.work/args.dataset/(args.model or "visual")/str(args.seed)/args.schedule.lower().replace(" ","_")
    if args.task=="generate" and not (args.upstream and args.weights):
        p.error("Supply --upstream and --weights")
    if args.task=="score" and not args.product:
        p.error("Supply --product for product similarity")
    if args.task=="trigger" and not args.clip:
        p.error("Supply --clip for the zero-shot classifier")
    if (args.task!="generate" or dress) and not args.atr:
        p.error("Supply --atr for source parsing")
    import setuptools
    import torch
    torch.set_num_threads(3)
    atr = metrics.load_schp_atr_session(args.atr) if args.atr else None
    if args.task=="generate":
        pipe,utils = backbones.load(args.model,args.upstream,args.weights)
        folder.mkdir(parents=True,exist_ok=True)
    else:
        target = folder if args.task=="score" else args.work/args.dataset/"trigger"
        target.mkdir(parents=True,exist_ok=True)
        name = ("subset" if args.subset else "split")+f"-{args.start}-{len(pairs)}.csv"
        output = target/name
        if output.exists():
            p.error(f"Already exists: {output}")
        if args.task=="score":
            encoder = metrics.load_product_scorer(args.product)
            records = [["row","lower_mae","sleeve_fraction","product_clip"]]
        else:
            classifier = visual_trigger.CLIPZeroShotSleeveClassifier(args.clip)
            records = [["row","source_long","target_long","fallback"]]
    for row,pair in pairs:
        path = folder/f"{row:04}.png"
        if args.task=="generate" and path.exists():
            benchmark.read_image(path)
            continue
        sample = benchmark.prepare(args.data,pair,tags,atr)
        person,item = sample["person"],sample["cloth"]
        if args.task=="score":
            values = benchmark.measure(sample,benchmark.read_image(path),atr,encoder)
            records.append([row,*values])
        elif args.task=="trigger":
            values = inference.visual_classes(person,item,sample["catalog_mask"],sample["pose"],
                                               sample["source_atr"],sample["roi"],classifier)
            records.append([row,*map(int,values)])
        else:
            if args.model=="idm":
                pose = benchmark.read_image(args.data/"test/image-densepose"/pair[0])
                image = inference.run_idm(pipe,person,item,sample["masks"],pose,
                                          sample["caption"],args.schedule,args.seed)
            else:
                image = inference.run_cat(pipe,person,item,sample["masks"],args.schedule,utils,args.seed)
            tmp = path.with_suffix(".tmp")
            image.save(tmp,format="PNG")
            os.replace(tmp,path)
    if args.task!="generate":
        with output.open("x",newline="") as f:
            csv.writer(f).writerows(records)
        print(output)
    print(args.task,len(pairs),"requests complete")


if __name__=="__main__":
    main()
