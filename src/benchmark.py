"""Native-size inputs and image-level evaluation for the two test splits."""
import json
from pathlib import Path
import numpy as np
from PIL import Image

from .mask_builder import (build_vitonhd_mask_pair, build_dresscode_mask_pair,
                           mask_to_pil, select_primary_person)
from .metrics import (compute_source_garment_roi, compute_lower_garment_mae,
                      compute_sleeve_coverage, segment_schp_atr)
from .visual_trigger import crop_catalog_foreground


def metadata(path):
    result = {}
    for group in json.loads(Path(path).read_text()).values():
        for item in group:
            fields = item["tag_info"]
            caption = "".join(t["tag_category"]+" " for k in ("sleeveLength","neckLine","item")
                              for t in fields if t["tag_name"]==k and t["tag_category"] is not None)
            sleeve = next((t["tag_category"] for t in fields
                           if t["tag_name"]=="sleeveLength" and t["tag_category"]),None)
            if result.setdefault(item["file_name"],(caption,sleeve)) != (caption,sleeve):
                raise ValueError("Conflicting catalog records")
    return result


def read_image(path,mode="RGB"):
    with Image.open(path) as im:
        if im.size!=(768,1024):
            raise ValueError(f"Expected 768 x 1024, got {im.size}")
        return im.convert(mode) if mode else im.copy()


def prepare(root, pair, tags, atr=None):
    """A None metadata argument selects Dress Code upper-body inputs."""
    import cv2  # Require the original rasterizer on real data.
    cv2.setNumThreads(1)
    x,c = pair
    stem = Path(x).stem
    dress = tags is None
    base = Path(root) if dress else Path(root)/"test"
    person = read_image(base/("person" if dress else "image")/x)
    cloth = read_image(base/"cloth"/c)
    ref = segment_schp_atr(atr,person) if atr is not None else None
    if dress:
        if ref is None:
            raise ValueError("Dress Code requires source ATR parsing")
        original = read_image(base/"mask"/(stem+".png"),"L")
        o,r = build_dresscode_mask_pair(original,ref)
        small = Image.fromarray(np.isin(ref,[4,7]).astype("uint8")).resize((384,512),Image.Resampling.NEAREST)
        box = compute_source_garment_roi(np.asarray(small),(1,))
        info = dict(pose=None,caption=None,target=None,catalog_mask=None)
    else:
        doc = json.loads((base/"openpose_json"/(stem+"_keypoints.json")).read_text())
        pose = select_primary_person(doc)
        lip = read_image(base/"image-parse-v3"/(stem+".png"),None)
        original = read_image(base/"agnostic-mask"/(stem+"_mask.png"),"L")
        o,r = build_vitonhd_mask_pair(original,lip,pose)
        box = compute_source_garment_roi(np.asarray(lip.resize((384,512),Image.Resampling.NEAREST)))
        caption,target = tags.get(c,("shirts",None))
        info = dict(pose=pose,caption=caption,target=target,
                    catalog_mask=read_image(base/"cloth-mask"/c,"L"))
    return dict(person=person,cloth=cloth,roi=box,source_atr=ref,
                masks={"O":mask_to_pil(o),"R":mask_to_pil(r)},**info)


def measure(sample,image,atr,encoder):
    ref = sample["source_atr"]
    lower = compute_lower_garment_mae(sample["person"],image,ref)
    sleeve = None
    if sample["pose"] is not None:
        sleeve = compute_sleeve_coverage(segment_schp_atr(atr,image),ref,sample["pose"],sample["target"])
    item = crop_catalog_foreground(sample["cloth"],sample["catalog_mask"])
    return lower,sleeve,encoder.score_output(image,item,sample["roi"])
