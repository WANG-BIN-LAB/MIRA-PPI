"""Exercise the CLI on temporary synthetic graphs without reading any SHS data."""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
import run


class CommandTests(unittest.TestCase):
    def test_temporary_dataset(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "data/SHS27k"
            folder.mkdir(parents=True)
            (folder / "protein.SHS27k.sequences.dictionary.csv").write_text(
                "a,ACDEFGHI\nb,ACDEFGHI\nc,ACDEFGHI\nd,ACDEFGHI\n")
            (folder / "protein.actions.SHS27k.txt").write_text(
                "item_id_a\titem_id_b\tmode\na\tb\treaction\na\tc\tbinding\n"
                "b\tc\tptmod\nb\td\tcatalysis\n")
            (folder / "SHS27k_random.json").write_text(json.dumps(
                dict(train_index=[0, 1], val_index=[2], test_index=[3])))
            for mod in ("seq", "func", "struct"):
                torch.save([torch.ones(9, 4) for _ in range(4)],
                           folder / f"amino_protein_{mod}.nodes.SHS27k.pt")
            for name in ("rball", "knn"):
                edges = np.empty(4, dtype=object)
                for i in range(4):
                    edges[i] = (np.arange(9), np.roll(np.arange(9), 1))
                np.save(folder / f"amino_protein.{name}.edges.SHS27k.npy", edges)
            cfg = json.loads((Path(run.__file__).parent / "configs/SHS27k_random.json").read_text())
            for m in ("seq", "struct", "func"):
                cfg["protein_emb_dim_" + m] = 4
                cfg["prot_" + m + "_emb_dim"] = 4
            cfg.update(pretrain_epoch=1, co_attn_dim=4)
            (root / "configs").mkdir()
            (root / "configs/SHS27k_random.json").write_text(json.dumps(cfg))
            old = os.getcwd()
            try:
                os.chdir(root)
                with patch.object(run, "__file__", str(root / "run.py")):
                    for stage in ("prepare", "check", "train", "train --resume", "test"):
                        with patch.object(sys, "argv", ["run.py", *stage.split(), "--dataset", "SHS27k"]):
                            run.main()
                with np.load("runs/SHS27k/random/seed1111/test_predictions.npz") as saved:
                    self.assertEqual(saved["scores"].shape, (1, 7))
                    self.assertEqual(saved["pair_indices"].tolist(), [3])
                    np.testing.assert_array_equal(saved["predictions"], saved["scores"] > 0)
            finally:
                os.chdir(old)
