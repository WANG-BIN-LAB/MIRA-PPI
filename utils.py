import os
import dgl
import torch
import hashlib
import pickle
import random
import numpy as np

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


_DGL_INT32_LIMIT = 2 ** 31 - 1


def prepare_dgl_graph_for_message_passing(
        graph, use_int32=True, sparse_format='csr_csc'):
    """Prepare graph structure on CPU before a large graph reaches CUDA.

    DGL otherwise copies the default int64 COO structure to CUDA and may sort
    it lazily during the first GSpMM.  On large variable-sized protein batches
    that temporary CUDA sort workspace can be the allocation that causes an
    OOM.  The graph topology and feature values are unchanged here: IDs are
    narrowed only after an explicit range check, and the requested sparse
    representation is materialized while the graph is still on CPU.
    """
    if sparse_format not in ('coo', 'csr_csc'):
        raise ValueError(
            "sparse_format must be 'coo' or 'csr_csc' for GraphConv."
        )

    if use_int32:
        node_count = sum(graph.num_nodes(ntype) for ntype in graph.ntypes)
        edge_counts = [
            graph.num_edges(etype) for etype in graph.canonical_etypes
        ]
        if node_count >= _DGL_INT32_LIMIT or any(
            edge_count >= _DGL_INT32_LIMIT for edge_count in edge_counts
        ):
            raise ValueError(
                'A DGL batch exceeds the int32 node/edge ID range; '
                'rerun with --dgl_int32_graphs 0.'
            )
        graph = graph.int()

    # GraphConv(norm='both') needs outgoing degrees (CSR or COO) while GSpMM
    # needs incoming adjacency (CSC or COO) in the server's DGL build.  Keeping
    # CSR+CSC therefore avoids the CUDA-side COO sort without disabling either
    # operation.  create_formats_() materializes both while still on CPU.
    allowed_formats = (
        ['csr', 'csc'] if sparse_format == 'csr_csc' else 'coo'
    )
    graph = graph.formats(allowed_formats)
    graph.create_formats_()
    return graph

def set_seed(seed):
    np.random.seed(seed)
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ":16:8"
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.enabled = False
    torch.backends.cudnn.benchmark = False

def evaluat_metrics(output, label):
    TP = 0
    FP = 0
    TN = 0
    FN = 0

    pre_y = (torch.sigmoid(output) > 0.5).numpy()
    truth_y = label.numpy()
    N, C = pre_y.shape

    for i in range(N):
        for j in range(C):
            if pre_y[i][j] == truth_y[i][j]:
                if truth_y[i][j] == 1:
                    TP += 1
                else:
                    TN += 1
            elif truth_y[i][j] == 1:
                FN += 1
            elif truth_y[i][j] == 0:
                FP += 1

    Precision = TP / (TP + FP + 1e-10)
    Recall = TP / (TP + FN + 1e-10)
    F1_score = 2 * Precision * Recall / (Precision + Recall + 1e-10)
    return F1_score

def get_global_mapping_matrix(batched_motif_to_aa_mapping_matrix_list):
    batched_motif_to_aa_mapping_matrix_list = [t.to(device) for t in batched_motif_to_aa_mapping_matrix_list]
    aa_batch = torch.tensor([tensor.size(1) for tensor in batched_motif_to_aa_mapping_matrix_list])
    motif_batch = torch.tensor([tensor.size(0) for tensor in batched_motif_to_aa_mapping_matrix_list])

    aa_offsets = torch.cat([aa_batch.new_zeros(1), aa_batch.cumsum(dim=0)[:-1]], dim=0)
    motif_offsets = torch.cat([motif_batch.new_zeros(1), motif_batch.cumsum(dim=0)[:-1]], dim=0)

    total_aa = sum(aa_batch)
    total_motif = sum(motif_batch)
    all_indices = []
    all_values = []

    for idx, dense_mapping_matrix in enumerate(batched_motif_to_aa_mapping_matrix_list):
        mapping_matrix = torch.sparse_coo_tensor(dense_mapping_matrix.nonzero().T, dense_mapping_matrix[dense_mapping_matrix != 0], dense_mapping_matrix.size())

        indices = mapping_matrix._indices()
        values = mapping_matrix._values()
        aa_offset = aa_offsets[idx]
        motif_offset = motif_offsets[idx]

        adjusted_indices = indices.clone()
        adjusted_indices[0, :] += motif_offset
        adjusted_indices[1, :] += aa_offset

        all_indices.append(adjusted_indices)
        all_values.append(values)

    global_indices = torch.cat(all_indices, dim=1)
    global_values = torch.cat(all_values)
    global_mapping_matrix = torch.sparse_coo_tensor(
        global_indices, global_values, size=(total_motif, total_aa)
    )
    return global_mapping_matrix, motif_batch

def collate_dgl(batch, use_int32_graphs=True, sparse_format='csr_csc'):
    ppi_idx_list, amino_graph1, amino_graph2, batched_motif_to_aa_mapping_matrix1_list, batched_motif_to_aa_mapping_matrix2_list, r_labels = map(list, zip(*batch))
    batched_amino_graph1 = prepare_dgl_graph_for_message_passing(
        dgl.batch(amino_graph1),
        use_int32=use_int32_graphs,
        sparse_format=sparse_format,
    )
    batched_amino_graph2 = prepare_dgl_graph_for_message_passing(
        dgl.batch(amino_graph2),
        use_int32=use_int32_graphs,
        sparse_format=sparse_format,
    )
    r_labels = torch.stack(r_labels, dim=0)
    return ppi_idx_list, batched_amino_graph1, batched_amino_graph2, batched_motif_to_aa_mapping_matrix1_list, batched_motif_to_aa_mapping_matrix2_list, r_labels
def capture_rng():
    return (random.getstate(), np.random.get_state(), torch.get_rng_state().clone(),
            [s.clone() for s in torch.cuda.get_rng_state_all()]
            if torch.cuda.is_available() else [])

def restore_rng(state):
    random.setstate(state[0])
    np.random.set_state(state[1])
    torch.set_rng_state(state[2])
    if state[3]:
        torch.cuda.set_rng_state_all(state[3])

def rng_hash(state):
    h = hashlib.sha256(pickle.dumps((state[0], state[1]), protocol=4))
    for tensor in [state[2], *state[3]]:
        h.update(tensor.cpu().numpy().tobytes())
    return h.hexdigest()
