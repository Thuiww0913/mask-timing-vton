"""Checks of the CPU release, independent of model or dataset downloads."""
import csv
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.visual_trigger import decide_schedule_from_tags, classify_transition_group
from src.inference import visual_classes
from src.mask_builder import build_dresscode_mask_pair
from src.paired_switching import apply_step_end_switch
from src.schedules import CATVTON_SCHEDULES, IDMVTON_SCHEDULES
from scripts.recompute import cohort, scores, weighted
from scripts.distribution import distribution


class Release(unittest.TestCase):
    def test_sampler_return_to_original(self):
        for table in (IDMVTON_SCHEDULES,CATVTON_SCHEDULES):
            for spec in table.values():
                seq=spec.sequence
                pairs={"O":("o","vo"),"R":("r","vr")}
                state=dict(zip(("mask","masked_image_latents"),pairs[seq[0]]))
                for i,mark in enumerate(seq):
                    self.assertEqual((state["mask"],state["masked_image_latents"]),pairs[mark])
                    state=apply_step_end_switch(seq,i,state,pairs)

    def test_strict_gate(self):
        for x,y in [("Cropped Sleeve","Long Sleeve"),("Long Sleeve","Cropped Sleeve"),(None,"Long Sleeve")]:
            self.assertEqual(classify_transition_group(x,y),"remaining")
            self.assertEqual(decide_schedule_from_tags("IDM-VTON",x,y),"Original")
        with self.assertRaises(ValueError):
            decide_schedule_from_tags("Unknown",None,None)

    def test_visual_fallback(self):
        class Dummy:
            def predict(self, im):
                return im.size==(12,12),(0.,0.)
        im=Image.new("RGB",(12,12))
        self.assertEqual(visual_classes(im,im,None,{},np.zeros((12,12)),(1,1,4,4),Dummy()),
                         (False,True,True))

    def test_boolean_mask(self):
        o=np.eye(20,dtype=bool)
        mask=np.zeros_like(o,dtype=np.uint8)
        mask[3:6,3:6]=4
        self.assertTrue(np.array_equal(build_dresscode_mask_pair(o,mask)[0],o))

    def test_cohort(self):
        g,order,sub=cohort()
        self.assertEqual(len(set(sub)),300)
        self.assertEqual([int((g[sub]==k).sum()) for k in ["shorten","lengthen","remaining"]],[100]*3)
        x=scores("idm_early")-scores("idm_original")
        self.assertEqual(int(np.isfinite(x[:,:2]).all(axis=1).sum()),1721)
        self.assertAlmostEqual(weighted(g,x)[1],1.4222063,places=6)

    def test_distribution_rejects_incomplete_split(self):
        with self.assertRaises(ValueError):
            distribution(np.ones((300,2048)),np.ones((300,2048)))

    def test_grouped_timing_means(self):
        for f in ("idm_timing_curves_300","catvton_timing_curves_300"):
            with (ROOT/"results"/(f+".csv")).open() as fp:
                rows=list(csv.DictReader(fp))
            blocks={}
            for row in rows:
                key=tuple(row.get(k) for k in ("curve","position","start_step","duration_steps","metric"))
                blocks.setdefault(key,{})[row["stratum"]]=float(row["delta_vs_original"])
            for v in blocks.values():
                self.assertAlmostEqual((331*v["shorten"]+334*v["lengthen"]+1367*v["remaining"])/2032,
                                       v["weighted"],places=9)

    def test_manifest_filenames_and_digests(self):
        def digest(seq):
            return hashlib.sha256(json.dumps(seq,separators=(",",":")).encode()).hexdigest()
        digests = json.loads((ROOT/"manifests/pair_digests.json").read_text(encoding="utf-8"))
        with (ROOT/"manifests/vitonhd_cohort.csv").open(encoding="utf-8") as f:
            coh = list(csv.DictReader(f))
        with (ROOT/"manifests/vitonhd_stratified_300.csv").open(encoding="utf-8") as f:
            sub = list(csv.DictReader(f))
        with (ROOT/"manifests/dresscode_300_upper.csv").open(encoding="utf-8") as f:
            dc = list(csv.DictReader(f))
        self.assertEqual(len(coh), 2032)
        self.assertEqual(len(sub), 300)
        self.assertEqual(len(dc), 300)
        self.assertEqual(digest([[r["person"], r["cloth"]] for r in coh]), digests["vitonhd_pairs"])
        self.assertEqual(digest([r["person"] for r in sub]), digests["vitonhd_sample"])
        self.assertEqual(digest([[r["source"], r["target"]] for r in dc]), digests["dresscode_sample"])

    def test_script_imports(self):
        res = subprocess.run(
            [sys.executable, "-c", "import scripts.recompute, scripts.diagnostics, scripts.table3, scripts.verify_pairs"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
        )
        self.assertEqual(res.returncode, 0, res.stderr)

    def test_cli_help_entrypoints(self):
        for script in ("recompute.py", "inspect_tables.py", "benchmark.py", "table3.py", "distribution.py", "verify_pairs.py", "verify_assets.py"):
            res = subprocess.run(
                [sys.executable, str(ROOT / "scripts" / script), "--help"],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
            )
            self.assertEqual(res.returncode, 0, f"{script} --help failed: {res.stderr}")

    def test_verify_pairs_end_to_end_on_manifests(self):
        with tempfile.TemporaryDirectory() as tmp:
            vp = Path(tmp) / "test_pairs.txt"
            with (ROOT / "manifests/vitonhd_cohort.csv").open(encoding="utf-8") as f:
                vp.write_text("\n".join(f"{r['person']} {r['cloth']}" for r in csv.DictReader(f)) + "\n", encoding="utf-8")
            res = subprocess.run(
                [sys.executable, str(ROOT / "scripts/verify_pairs.py"), "vitonhd", str(vp)],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn("vitonhd 300 ordered pairs matched", res.stdout)


if __name__=="__main__":
    unittest.main()
