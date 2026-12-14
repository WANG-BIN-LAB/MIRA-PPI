"""Small, offline tests using synthetic features and labels only."""
import json
from pathlib import Path
import tempfile
import unittest

import dgl
import torch
from dataloader import read_pairs, add_residue_graph_metadata
from joint_msm_own_refinement import joint_model
from utils import collate_dgl
from run import predict


class ReleaseTests(unittest.TestCase):
    def test_undirected_labels_and_split_checks(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "toy"
            folder.mkdir()
            (folder / "protein.toy.sequences.dictionary.csv").write_text("z,AC\na,DA\n")
            (folder / "protein.actions.toy.txt").write_text(
                "item_id_a\titem_id_b\tmode\nz\ta\treaction\na\tz\tbinding\na\tz\tbinding\n")
            split = folder / "toy_random.json"
            split.write_text(json.dumps(dict(train_index=[0], val_index=[], test_index=[])))
            pairs, labels, _ = read_pairs(tmp, "toy", "random")
            self.assertEqual(pairs.tolist(), [[1, 0]])
            self.assertEqual(labels.tolist(), [[1, 1, 0, 0, 0, 0, 0]])
            split.write_text(json.dumps(dict(train_index=[0], val_index=[], test_index=[0])))
            with self.assertRaises(ValueError):
                read_pairs(tmp, "toy", "random")

    def test_graph_to_seven_logits(self):
        root = Path(__file__).resolve().parents[1]
        cfg = json.loads((root / "configs/SHS27k_random.json").read_text())
        for modal in ["seq", "struct", "func"]:
            cfg["prot_" + modal + "_emb_dim"] = 4
            cfg["protein_emb_dim_" + modal] = 4
        cfg["co_attn_dim"] = 4
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = joint_model(cfg).to(device)
        def graph(n):
            ids = torch.arange(n)
            g = dgl.heterograph({("amino_acid", r, "amino_acid"): (ids, ids.roll(1))
                                 for r in ("SEQ", "STR_KNN", "STR_DIS")})
            for m in ["seq", "struct", "func"]:
                g.ndata[m + "_h"] = torch.randn(n, 4)
            return add_residue_graph_metadata(g)
        batch = collate_dgl([([i, i+1], graph(12+i), graph(15+i), None, None, torch.zeros(7))
                             for i in range(2)])
        out, _ = predict(model, [batch], device)
        self.assertEqual(tuple(out.shape), (2, 7))
