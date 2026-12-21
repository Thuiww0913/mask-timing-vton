"""Check local model and source files against the experiment fingerprints."""
from pathlib import Path
import argparse
import hashlib
import json

MAN = Path(__file__).resolve().parents[1]/"manifests"


def digest(path,algorithm):
    if algorithm=="git-sha1":
        h = hashlib.sha1()
        h.update(f"blob {path.stat().st_size}".encode() + bytes([0]))
    elif algorithm=="sha256":
        h = hashlib.sha256()
    else:
        raise ValueError(algorithm)
    with path.open("rb") as f:
        for block in iter(lambda:f.read(4*1024*1024),b""):
            h.update(block)
    return h.hexdigest()


def verify(model,upstream,weights):
    checks = [(upstream/file,"sha256",h) for name,file,h in json.loads((MAN/"upstream.json").read_text())
              if name==model and file.endswith(".py") and not file.startswith(("train_","ip_adapter/test_"))]
    keys = ["idm"] if model=="idm" else ["sd15","cat","vae"]
    for item in json.loads((MAN/"checkpoints.json").read_text()):
        if item["key"] in keys:
            path = weights/item["key"]/item["path"]
            if path.stat().st_size!=item["size"]:
                raise ValueError("Size mismatch: "+str(path))
            checks.append((path,item["algorithm"],item["digest"]))
    for path,algorithm,expected in checks:
        if digest(path,algorithm)!=expected:
            raise ValueError("Fingerprint mismatch: "+str(path))
    print(model,len(checks),"source files and model assets matched")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model",choices=("idm","cat"))
    p.add_argument("upstream",type=Path)
    p.add_argument("weights",type=Path)
    args = p.parse_args()
    verify(args.model,args.upstream,args.weights)
