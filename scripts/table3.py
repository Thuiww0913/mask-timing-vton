"""Extract CleanFID Inception arrays in request order and compute Table 3."""
from pathlib import Path
import argparse
import csv
import hashlib
import sys

import numpy as np

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from distribution import distribution
from recompute import ROOT, SYSTEMS, cohort, gates, load
from verify_pairs import validate

ARMS = {"idm": ("Original","Early","Middle","Late","Inner early","Inner late"),
        "cat": ("Original","Early","Late")}


def extract(data,work,assets,folder):
    import torch
    from cleanfid import fid
    from cleanfid.inception_torchscript import InceptionV3W

    with (assets/"inception-2015-12-05.pt").open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!="f58cb9b6ec323ed63459aa4fb441fe750cfe39fafad6da5cb504a16f19e958f4":
            raise ValueError("Unexpected Inception checkpoint")
    torch.set_num_threads(3)
    model = InceptionV3W(str(assets),download=False,resize_inside=False).eval()
    pairs = data/"test_pairs.txt"
    validate(pairs,"vitonhd")
    names = sorted(line.split()[0] for line in pairs.read_text(encoding="utf-8-sig").splitlines() if line.strip())
    paths = {"real":[data/"test/image"/name for name in names]}
    for key,labels in ARMS.items():
        for name in labels:
            suffix = name.lower().replace(" ","_")
            base = work/"vitonhd"/key/"42"/suffix
            paths[key+"_"+suffix] = [base/f"{i:04}.png" for i in range(1,2033)]
    for files in paths.values():
        for f in files:
            if not f.is_file():
                raise FileNotFoundError(f)
    folder.mkdir(parents=True,exist_ok=False)
    with torch.inference_mode():
        for label,files in paths.items():
            x = fid.get_files_features(list(map(str,files)),model=model,num_workers=0,
                         batch_size=8,device=torch.device("cpu"),mode="clean",verbose=False,
                         description="native clean")
            if x.shape!=(2032,2048):
                raise ValueError(label)
            np.save(folder/(label+".npy"),x,allow_pickle=False)
            print("Saved",label,flush=True)


def estimate(folder):
    def array(key):
        return np.load(folder/(key+".npy"),allow_pickle=False,mmap_mode="r")
    real = array("real")
    masks = gates(cohort()[0])
    for system,prefix in SYSTEMS.items():
        arms = {name:array(prefix+"_"+name.lower().replace(" ","_")) for name in ARMS[prefix]}
        for label,x in arms.items():
            yield system,label,*distribution(real,x)
        for label,mask in masks[system].items():
            x = np.where(mask[:,None],arms["Early"],arms["Original"])
            yield system,label,*distribution(real,x)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path,help="Feature directory outside the repository")
    parser.add_argument("--extract",type=Path,nargs=3,metavar=("DATA","WORK","INCEPTION_DIR"))
    parser.add_argument("--check",action="store_true",help="Compare against Table 3 reference values to 3 decimals")
    args = parser.parse_args()
    if args.extract:
        if args.folder.resolve().is_relative_to(ROOT):
            parser.error("Use an external feature directory")
        extract(*args.extract,args.folder)
        return
    expected = {(r["system"],r["schedule"]):r for r in load("results/table3_product_distribution.csv")}
    writer = csv.writer(sys.stdout)
    writer.writerow(["system","schedule","fid","kid_x1000"])
    differences = []
    for system,label,f,k in estimate(args.folder):
        writer.writerow([system,label,f,k])
        row = expected.pop((system,label))
        if any(round(x,3)!=round(float(row[key]),3) for x,key in ((f,"fid"),(k,"kid_x1000"))):
            differences.append((system,label))
    if args.check and (expected or differences):
        raise SystemExit(f"Different at 3 decimals: {differences}, missing: {list(expected)}")


if __name__=="__main__":
    main()
