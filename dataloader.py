"""Read the released multimodal graphs and reconstruct the canonical pair order."""
import csv
import json
import pickle
from pathlib import Path

import dgl
import lmdb
import tempfile
import numpy as np
import torch
from tqdm import tqdm

MODES = "reaction binding ptmod activation inhibition catalysis expression".split()

def add_residue_graph_metadata(graph):
    """Adds lightweight position metadata without rebuilding existing LMDB caches."""
    num_nodes = graph.num_nodes('amino_acid')
    if 'seq_pos' not in graph.ndata:
        residue_count = max(num_nodes - 1, 1)
        denominator = max(residue_count - 1, 1)
        seq_pos = torch.arange(num_nodes, dtype=torch.float32) / denominator
        if num_nodes > 0:
            seq_pos[-1] = 0.0
        graph.ndata['seq_pos'] = seq_pos
    if 'is_global' not in graph.ndata:
        is_global = torch.zeros(num_nodes, dtype=torch.bool)
        if num_nodes > 0:
            is_global[-1] = True
        graph.ndata['is_global'] = is_global
    return graph

def get_amino_dgl_graph(prot_r_edge_path, prot_k_edge_path, dataset, modality):
    if modality == 'all':
        modals = ['seq', 'struct', 'func']
    else:
        modals = modality.split('_')

    prot_node_path = []
    for m in modals:
        prot_node_path.append('data/{}/amino_protein_{}.nodes.{}.pt'.format(dataset, m, dataset))

    prot_r_edge = np.load(prot_r_edge_path, allow_pickle=True)
    prot_k_edge = np.load(prot_k_edge_path, allow_pickle=True)

    prot_node = []
    for p in prot_node_path:
        prot_node.append(torch.load(p, map_location="cpu"))

    if any(len(x) != len(prot_r_edge) for x in [prot_k_edge, *prot_node]):
        raise ValueError("Feature and edge counts differ")
    target = Path("data") / dataset / f"{dataset}_protein_amino_graphs_{modality}_lmdb"
    if target.exists():
        raise FileExistsError(target)
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        staging = Path(temp) / "cache"
        with lmdb.open(str(staging), map_size=int(1e12)) as env:
            for idx, graph in enumerate(_graphs(prot_r_edge, prot_k_edge, prot_node, modals)):
                with env.begin(write=True) as txn:
                    txn.put(f"graph_{idx}".encode(), pickle.dumps(graph))
        staging.rename(target)
    return target


def _graphs(prot_r_edge, prot_k_edge, prot_node, modals):
    for i in tqdm(range(len(prot_r_edge))):
        prot_seq = []
        num_nodes = prot_node[0][i].shape[0]

        for k in range(1, len(prot_node)):
            assert prot_node[0][i].shape[0] == prot_node[k][i].shape[0]

        for j in range(num_nodes-2):
            prot_seq.append((j, j+1))
            prot_seq.append((j+1, j))

        for j in range(num_nodes-1):
            prot_seq.append((j, num_nodes-1))
            prot_seq.append((num_nodes-1, j))

        prot_g = dgl.heterograph({('amino_acid', 'SEQ', 'amino_acid') : prot_seq,
                                    ('amino_acid', 'STR_KNN', 'amino_acid') : prot_k_edge[i],
                                    ('amino_acid', 'STR_DIS', 'amino_acid') : prot_r_edge[i]
                            }, num_nodes_dict={'amino_acid': num_nodes}
                            )

        for k, m in enumerate(modals):
            prot_g.ndata[f'{m}_h'] = prot_node[k][i]

        add_residue_graph_metadata(prot_g)

        yield prot_g


def read_pairs(root, dataset, split):
    folder = Path(root) / dataset
    with (folder / f"protein.{dataset}.sequences.dictionary.csv").open() as stream:
        proteins = [row[0] for row in csv.reader(stream)]
    ids = {v: i for i, v in enumerate(proteins)}
    if len(ids) != len(proteins):
        raise ValueError("Duplicate protein IDs")
    labels = {}
    with (folder / f"protein.actions.{dataset}.txt").open() as stream:
        for r in csv.DictReader(stream, delimiter="\t"):
            pair = tuple(sorted((r["item_id_a"], r["item_id_b"])))
            labels.setdefault(pair, [0]*7)[MODES.index(r["mode"])] = 1
    pairs = np.array([(ids[a], ids[b]) for a, b in labels], dtype=np.int64)
    y = np.array(list(labels.values()), dtype=np.float32)
    indices = json.loads((folder / f"{dataset}_{split}.json").read_text())
    if sorted(i for k in ("train_index", "val_index", "test_index") for i in indices[k]) != list(range(len(y))):
        raise ValueError("Split indices must partition all pairs exactly once")
    return pairs, y, indices


class GraphPairs(torch.utils.data.Dataset):
    def __init__(self, env, pairs, labels, indices):
        self.env = env
        self.pairs = pairs
        self.labels = labels
        self.indices = indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        i = self.indices[index]
        pair = self.pairs[i]
        with self.env.begin() as txn:
            graphs = []
            for protein in pair:
                value = txn.get(f"graph_{protein}".encode())
                if value is None:
                    raise KeyError(f"Missing graph for protein {protein}")
                graphs.append(add_residue_graph_metadata(pickle.loads(value)))
        return pair, *graphs, None, None, torch.from_numpy(self.labels[i])
