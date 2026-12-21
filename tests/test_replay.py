"""Paired records, policy semantics, conditional sampling and diagnostics."""
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.path.insert(1,str(ROOT/"scripts"))
from scripts.recompute import cohort, confusion, gates, get_arms, load, triggers
from scripts.verify_assets import digest
from src.visual_trigger import decide_schedule_from_predictions
from scripts.diagnostics import dresscode, localization
from src.benchmark import metadata


class ReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.groups,_,cls.sub = cohort()
        cls.bank = get_arms(cls.groups)

    def test_visual_decisions(self):
        masks = gates(self.groups)
        predictions = list(zip(*triggers()))
        for model,rule,m in (("IDM-VTON","Auto (tag-free)",914),("CatVTON","Auto-Lengthening",523)):
            actual = [decide_schedule_from_predictions(model,s,t)=="Early" for s,t in predictions]
            np.testing.assert_array_equal(actual,masks[model][rule])
            self.assertEqual(sum(actual),m)
            self.assertEqual(masks[model][f"Draw {m}"].sum(),m)
        self.assertEqual(sum(int(r["support"])==0 for r in load("measurements/visual.csv")),41)

    def test_tag_and_auto_are_distinct(self):
        known = confusion(self.groups)
        self.assertEqual(known.sum(),1723)
        masks = gates(self.groups)
        self.assertEqual(masks["IDM-VTON"]["Tag"][~known].sum(),0)
        self.assertEqual(masks["CatVTON"]["Auto-Lengthening"][~known].sum(),83)
        self.assertEqual(masks["IDM-VTON"]["Auto (tag-free)"][~known].sum(),143)

    def test_no_cross_pair_substitution(self):
        for model,rules in gates(self.groups).items():
            arms = self.bank[model]
            for key,mask in rules.items():
                np.testing.assert_array_equal(arms[key][mask],arms["Early"][mask])
                np.testing.assert_array_equal(arms[key][~mask],arms["Original"][~mask])

    def test_partial_inner_scope(self):
        x = self.bank["CatVTON"]["Inner late"]
        self.assertFalse(np.isfinite(x[:,2]).any())
        np.testing.assert_array_equal(np.isfinite(x).sum(0),[297,284,0])
        self.assertTrue(np.isnan(np.delete(x,self.sub,axis=0)).all())

    def test_waist_pairing(self):
        localization(self.groups,self.sub,self.bank)

    def test_dresscode(self):
        dresscode(self.bank)

    def test_empty_git_blob(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)/"empty"
            p.touch()
            self.assertEqual(digest(p,"git-sha1"),"e69de29bb2d1d6434b8b29ae775ad8c2e48c5391")

    def test_caption_order(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)/"tags.json"
            p.write_text('{"test":[{"file_name":"item","tag_info":['
                         '{"tag_name":"item","tag_category":"top"},'
                         '{"tag_name":"sleeveLength","tag_category":"Long Sleeve"}]}]}')
            self.assertEqual(metadata(p)["item"],("Long Sleeve top ","Long Sleeve"))
