"""Pair classification components adapted from MMM-PPI. See NOTICE.md."""
from collections import OrderedDict
from tqdm import tqdm
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from dgl.nn.pytorch import GraphConv, HeteroGraphConv
from utils import get_global_mapping_matrix
MRCA_DEFAULTS = dict(arch='residual', common_dim=8, n_heads=2, dropout=0.4,
                     mode='motif2res', partner_source='partner')

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def split_real_residue_features(node_features, batched_graph):
    """Split a batched protein graph and remove its global-like nodes.

    New graph caches identify those nodes with ``is_global``. For old caches
    without that field, MMM-PPI's established convention is used: the final
    node of every protein graph is the global-like node.
    """
    batch_sizes = batched_graph.batch_num_nodes(
        'amino_acid'
    ).detach().cpu().tolist()
    if sum(batch_sizes) != node_features.shape[0]:
        raise ValueError(
            'node feature count does not match the batched amino-acid graph'
        )

    feature_chunks = torch.split(node_features, batch_sizes)
    if 'is_global' in batched_graph.ndata:
        global_mask = batched_graph.ndata['is_global'].to(
            device=node_features.device
        ).bool()
        mask_chunks = torch.split(global_mask, batch_sizes)
        residue_chunks = [
            features[~mask]
            for features, mask in zip(feature_chunks, mask_chunks)
        ]
    else:
        residue_chunks = [features[:-1] for features in feature_chunks]

    if any(features.shape[0] == 0 for features in residue_chunks):
        raise ValueError('each protein must contain at least one real residue')
    return tuple(residue_chunks)


class SymmetricEdgeScorer(nn.Module):
    """Scores an undirected residue pair without materializing a large concatenation."""

    def __init__(self, gate_dim, hidden_dim, num_relations, dropout):
        super().__init__()
        self.sum_proj = nn.Linear(gate_dim, hidden_dim, bias=False)
        self.diff_proj = nn.Linear(gate_dim, hidden_dim, bias=False)
        self.prod_proj = nn.Linear(gate_dim, hidden_dim, bias=False)
        self.gap_proj = nn.Linear(1, hidden_dim, bias=False)
        self.relation_embedding = nn.Embedding(num_relations, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(hidden_dim, 1)

        # The complete gated model starts exactly from the original unweighted graph.
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, src_features, dst_features, sequence_gap, relation_index):
        hidden = self.sum_proj(src_features + dst_features)
        hidden = hidden + self.diff_proj(torch.abs(src_features - dst_features))
        hidden = hidden + self.prod_proj(src_features * dst_features)
        hidden = hidden + self.gap_proj(sequence_gap)
        hidden = hidden + self.relation_embedding.weight[relation_index].unsqueeze(0)
        hidden = self.dropout(F.relu(self.norm(hidden)))
        return self.output(hidden).squeeze(-1)


class ResidueEdgeGate(nn.Module):
    """Biophysically anchored edge refinement on the existing spatial graph.

    ``shared`` produces one set of weights from the consensus of all available
    modalities and applies it to every HGNN branch. ``modality`` produces a
    separate set for every branch. No mode adds or removes graph edges.
    """

    spatial_relations = ('STR_KNN', 'STR_DIS')

    def __init__(self, param, modals):
        super().__init__()
        self.mode = param['edge_gate_mode']
        self.modals = list(modals)
        self.max_eta = float(param['edge_gate_eta'])
        self.register_buffer('_current_eta', torch.tensor(self.max_eta, dtype=torch.float32))
        self.warmup_epochs = int(param['edge_gate_warmup_epochs'])
        gate_dim = int(param['edge_gate_dim'])
        hidden_dim = int(param['edge_gate_hidden_dim'])
        dropout = float(param['edge_gate_dropout'])

        input_dims = {
            'seq': int(param['prot_seq_emb_dim']),
            'struct': int(param['prot_struct_emb_dim']),
            'func': int(param['prot_func_emb_dim']),
        }
        self.projections = nn.ModuleDict({
            modal: nn.Sequential(
                nn.Linear(input_dims[modal], gate_dim, bias=False),
                nn.LayerNorm(gate_dim),
            )
            for modal in self.modals
        })

        if self.mode == 'shared':
            self.shared_scorer = SymmetricEdgeScorer(
                gate_dim, hidden_dim, len(self.spatial_relations), dropout
            )
        elif self.mode == 'modality':
            self.modality_scorers = nn.ModuleDict({
                modal: SymmetricEdgeScorer(
                    gate_dim, hidden_dim, len(self.spatial_relations), dropout
                )
                for modal in self.modals
            })
        else:
            raise ValueError("edge_gate_mode must be 'shared' or 'modality'")

        self._regularization_terms = []
        self._mean_regularization_terms = []
        self._last_stats = {}

    def begin_batch(self):
        self._regularization_terms = []
        self._mean_regularization_terms = []
        self._last_stats = {}

    @property
    def current_eta(self):
        return float(self._current_eta.detach().cpu())

    def set_epoch(self, epoch):
        if self.warmup_epochs <= 0:
            eta = self.max_eta
        else:
            progress = min(max(float(epoch), 0.0) / self.warmup_epochs, 1.0)
            eta = self.max_eta * progress
        self._current_eta.fill_(eta)

    def set_eta_for_test(self, eta):
        """Overrides eta for the numerical no-op test."""
        self._current_eta.fill_(float(eta))

    @staticmethod
    def _sequence_positions(graph, reference_tensor):
        if 'seq_pos' in graph.ndata:
            return graph.ndata['seq_pos'].to(
                device=reference_tensor.device, dtype=reference_tensor.dtype
            )

        # Compatibility fallback for old LMDB graphs without the lazy feature.
        batch_sizes = graph.batch_num_nodes('amino_acid').detach().cpu().tolist()
        positions = []
        for num_nodes in batch_sizes:
            residue_count = max(int(num_nodes) - 1, 1)
            denominator = max(residue_count - 1, 1)
            pos = torch.arange(num_nodes, device=reference_tensor.device,
                               dtype=reference_tensor.dtype) / denominator
            if num_nodes > 0:
                pos[-1] = 0.0
            positions.append(pos)
        return torch.cat(positions, dim=0)

    def _score_relation(self, graph, projected, scorer, relation, relation_index, modal_key):
        src, dst = graph.edges(etype=relation)
        if src.numel() == 0:
            return projected.new_ones((0,))

        positions = self._sequence_positions(graph, projected)
        sequence_gap = torch.abs(positions[src] - positions[dst]).unsqueeze(-1)
        score = scorer(projected[src], projected[dst], sequence_gap, relation_index)
        weight = 1.0 + self._current_eta.to(dtype=score.dtype) * torch.tanh(score)

        # Spatial edges should not involve the final global-like node. If an old
        # cache contains such an edge, leave it untouched rather than gating it.
        learnable_edge = torch.ones_like(weight, dtype=torch.bool)
        if 'is_global' in graph.ndata:
            is_global = graph.ndata['is_global'].to(device=projected.device).bool()
            global_edge = is_global[src] | is_global[dst]
            learnable_edge = ~global_edge
            weight = torch.where(global_edge, torch.ones_like(weight), weight)

        # Exclude compatibility-only global-node edges from both penalties.  The
        # first term keeps refinement conservative; the second prevents the gate
        # from improving the loss merely by scaling an entire relation up/down.
        active_weight = weight[learnable_edge]
        if active_weight.numel() > 0:
            self._regularization_terms.append(torch.mean((active_weight - 1.0) ** 2))
            self._mean_regularization_terms.append((active_weight.mean() - 1.0) ** 2)
        stat_key = '{}:{}'.format(modal_key, relation)
        self._last_stats[stat_key] = {
            # Keep the small summaries on-device; convert only when logging.
            'mean': weight.detach().mean(),
            'min': weight.detach().min(),
            'max': weight.detach().max(),
        }
        return weight

    def forward(self, graph):
        projected = {
            modal: self.projections[modal](graph.ndata[f'{modal}_h'])
            for modal in self.modals
        }

        weights_by_modal = {}
        if self.mode == 'shared':
            consensus = torch.stack([projected[m] for m in self.modals], dim=0).mean(dim=0)
            shared_weights = {}
            for relation_index, relation in enumerate(self.spatial_relations):
                shared_weights[relation] = self._score_relation(
                    graph, consensus, self.shared_scorer, relation,
                    relation_index, 'shared'
                )
            for modal in self.modals:
                weights_by_modal[modal] = shared_weights
        else:
            for modal in self.modals:
                modal_weights = {}
                scorer = self.modality_scorers[modal]
                for relation_index, relation in enumerate(self.spatial_relations):
                    modal_weights[relation] = self._score_relation(
                        graph, projected[modal], scorer, relation,
                        relation_index, modal
                    )
                weights_by_modal[modal] = modal_weights
        return weights_by_modal

    def regularization_loss(self):
        if not self._regularization_terms:
            return next(self.parameters()).new_zeros(())
        return torch.stack(self._regularization_terms).mean()

    def mean_regularization_loss(self):
        if not self._mean_regularization_terms:
            return next(self.parameters()).new_zeros(())
        return torch.stack(self._mean_regularization_terms).mean()

    def last_stats(self):
        return dict(self._last_stats)


class ProteinConditionedRelationRouter(nn.Module):
    """Routes relation messages with one bounded coefficient set per protein.

    The final projection is zero-initialized, so softmax starts uniformly and
    every coefficient is exactly one.  Coefficients always sum to the number
    of relations, which changes their proportions without changing their
    average scale.
    """

    relation_names = ('SEQ', 'STR_KNN', 'STR_DIS')

    def __init__(self, input_dim, hidden_dim, strength, dropout):
        super().__init__()
        self.strength = float(strength)
        self.context_norm = nn.LayerNorm(input_dim)
        self.context_mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, len(self.relation_names)),
        )
        nn.init.zeros_(self.context_mlp[-1].weight)
        nn.init.zeros_(self.context_mlp[-1].bias)
        self._last_protein_coefficients = None

    @staticmethod
    def _graph_ids_and_residue_mask(graph, reference_tensor):
        batch_sizes = graph.batch_num_nodes('amino_acid').to(
            device=reference_tensor.device, dtype=torch.long
        )
        graph_ids = torch.repeat_interleave(
            torch.arange(batch_sizes.numel(), device=reference_tensor.device),
            batch_sizes,
        )

        if 'is_global' in graph.ndata:
            residue_mask = ~graph.ndata['is_global'].to(
                device=reference_tensor.device
            ).bool()
        else:
            # Old cached graphs use the final node of each protein as the
            # global-like node.  Excluding it keeps the context residue-based.
            residue_mask = torch.ones(
                graph_ids.numel(), dtype=torch.bool, device=reference_tensor.device
            )
            offsets = batch_sizes.cumsum(dim=0) - 1
            residue_mask[offsets] = False
        return graph_ids, residue_mask, batch_sizes.numel()

    def forward(self, graph, node_features):
        graph_ids, residue_mask, batch_size = self._graph_ids_and_residue_mask(
            graph, node_features
        )
        pooled = node_features.new_zeros((batch_size, node_features.shape[-1]))
        residue_graph_ids = graph_ids[residue_mask]
        pooled.index_add_(
            0, residue_graph_ids, node_features[residue_mask]
        )
        counts = node_features.new_zeros((batch_size, 1))
        counts.index_add_(
            0,
            residue_graph_ids,
            torch.ones_like(
                residue_graph_ids, dtype=node_features.dtype
            ).unsqueeze(-1),
        )
        pooled = pooled / counts.clamp_min(1.0)

        logits = self.context_mlp(self.context_norm(pooled))
        probabilities = torch.softmax(logits, dim=-1)
        relation_count = len(self.relation_names)
        coefficients = (
            (1.0 - self.strength)
            + self.strength * relation_count * probabilities
        )
        self._last_protein_coefficients = coefficients.detach()
        return coefficients[graph_ids], coefficients

    def last_stats(self):
        if self._last_protein_coefficients is None:
            return {}
        stats = {}
        coefficients = self._last_protein_coefficients
        for relation_index, relation in enumerate(self.relation_names):
            values = coefficients[:, relation_index]
            stats[relation] = {
                'mean': values.mean(),
                'min': values.min(),
                'max': values.max(),
            }
        return stats

class HGNN(nn.Module):
    relation_names = ProteinConditionedRelationRouter.relation_names

    def __init__(self, param, modality):
        super(HGNN, self).__init__()
        self.dropout = nn.Dropout(param['dropout_ratio'])
        self.layers = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.fc = nn.ModuleList()
        self.modality = modality

        if modality == 'seq':
            self.init_dim = param['prot_seq_emb_dim']
            self.num_layers = param['amino_gnn_layers_seq']
            self.hgnn_embed_gim = param['protein_emb_dim_seq']
        elif modality == 'struct':
            self.init_dim = param['prot_struct_emb_dim']
            self.num_layers = param['amino_gnn_layers_struct']
            self.hgnn_embed_gim = param['protein_emb_dim_struct']
        elif modality == 'func':
            self.init_dim = param['prot_func_emb_dim']
            self.num_layers = param['amino_gnn_layers_func']
            self.hgnn_embed_gim = param['protein_emb_dim_func']

        self.relation_router_mode = param.get('relation_router_mode', 'none')
        if self.relation_router_mode == 'protein':
            router_hidden_dim = int(param['relation_router_hidden_dim'])
            router_strength = float(param['relation_router_lambda'])
            router_dropout = float(param['relation_router_dropout'])
            layer_input_dims = [self.init_dim] + [
                self.hgnn_embed_gim for _ in range(self.num_layers - 1)
            ]
            self.relation_routers = nn.ModuleList([
                ProteinConditionedRelationRouter(
                    input_dim, router_hidden_dim, router_strength, router_dropout
                )
                for input_dim in layer_input_dims
            ])
        elif self.relation_router_mode != 'none':
            raise ValueError("relation_router_mode must be 'none' or 'protein'")

        self.norms.append(nn.BatchNorm1d(self.hgnn_embed_gim))
        self.fc.append(nn.Linear(self.hgnn_embed_gim, self.hgnn_embed_gim))
        self.layers.append(HeteroGraphConv({'SEQ' : GraphConv(self.init_dim, self.hgnn_embed_gim),
                                            'STR_KNN' : GraphConv(self.init_dim, self.hgnn_embed_gim),
                                            'STR_DIS' : GraphConv(self.init_dim, self.hgnn_embed_gim),
                                            }, aggregate='sum'))

        for i in range(self.num_layers - 1):
            self.norms.append(nn.BatchNorm1d(self.hgnn_embed_gim))
            self.fc.append(nn.Linear(self.hgnn_embed_gim, self.hgnn_embed_gim))
            self.layers.append(HeteroGraphConv({'SEQ' : GraphConv(self.hgnn_embed_gim, self.hgnn_embed_gim),
                                                'STR_KNN' : GraphConv(self.hgnn_embed_gim, self.hgnn_embed_gim),
                                                'STR_DIS' : GraphConv(self.hgnn_embed_gim, self.hgnn_embed_gim),
                                                }, aggregate='sum'))

    @staticmethod
    def _relation_message(layer, relation_graph, relation, node_features,
                          edge_weight):
        if edge_weight is None:
            return layer.mods[relation](relation_graph, node_features)
        return layer.mods[relation](
            relation_graph, node_features, edge_weight=edge_weight
        )

    def forward(self, batch_graph, modality, edge_weights=None,
                relation_graphs=None):
        x = batch_graph.ndata[f'{modality}_h']
        if self.relation_router_mode == 'protein' and relation_graphs is None:
            relation_graphs = {
                relation: batch_graph[
                    ('amino_acid', relation, 'amino_acid')
                ]
                for relation in self.relation_names
            }
        for l, layer in enumerate(self.layers):
            if self.relation_router_mode == 'protein':
                node_coefficients, _ = self.relation_routers[l](batch_graph, x)
                routed_message = None
                for relation_index, relation in enumerate(self.relation_names):
                    weight = None if edge_weights is None else edge_weights.get(relation)
                    message = self._relation_message(
                        layer, relation_graphs[relation], relation, x, weight
                    )
                    weighted_message = message * node_coefficients[
                        :, relation_index:relation_index + 1
                    ]
                    routed_message = (
                        weighted_message if routed_message is None
                        else routed_message + weighted_message
                    )
                # Streaming the weighted sum avoids both the [N, 3, D] stack
                # and a second equally large multiplication result.  It is
                # algebraically identical to stack(...).mul(...).sum(dim=1).
                x = {'amino_acid': routed_message}
            elif edge_weights is None:
                x = layer(batch_graph, {'amino_acid': x})
            else:
                mod_kwargs = {
                    relation: {'edge_weight': weight}
                    for relation, weight in edge_weights.items()
                }
                x = layer(
                    batch_graph,
                    {'amino_acid': x},
                    mod_kwargs=mod_kwargs,
                )
            x = self.norms[l](F.relu(self.fc[l](x['amino_acid'])))
            if l != self.num_layers - 1:
                x = self.dropout(x)

        return x

    def relation_router_stats(self):
        if self.relation_router_mode == 'none':
            return {}
        stats = {}
        for layer_index, router in enumerate(self.relation_routers):
            for relation, values in router.last_stats().items():
                stats['{}:L{}:{}'.format(
                    self.modality, layer_index + 1, relation
                )] = values
        return stats


class MLP(nn.Module):
    def __init__(self, inp_dim, hidden_dim, out_dim, num_layers=3, dropout=0.1):
        super().__init__()
        layer_list = OrderedDict()
        in_dim = inp_dim
        for l in range(num_layers):
            if l < num_layers - 1:
                layer_list['fc{}'.format(l)] = nn.Linear(in_dim, hidden_dim)
                if dropout > 0:
                    layer_list['drop{}'.format(l)] = nn.Dropout(p=dropout)
                in_dim = hidden_dim
            else:
                layer_list['fc_score'] = nn.Linear(in_dim, out_dim)
        self.network = nn.Sequential(layer_list)

    def forward(self, emb):
        out = self.network(emb)
        return out

class CoAttentionNetwork(nn.Module):
    def __init__(self, emb_dim, co_attn_dim):
        super(CoAttentionNetwork, self).__init__()
        self.W_q = nn.Parameter(torch.randn(co_attn_dim, emb_dim))
        self.W_v = nn.Parameter(torch.randn(co_attn_dim, emb_dim))
        self.W_mq = nn.Parameter(torch.randn(co_attn_dim, emb_dim))
        self.W_hq = nn.Parameter(torch.randn(1, co_attn_dim))
        self.W_mv = nn.Parameter(torch.randn(co_attn_dim, emb_dim))
        self.W_hv = nn.Parameter(torch.randn(1, co_attn_dim))
        self.tanh = nn.Tanh()
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, agg_features1, agg_features2, mask1, mask2):
        graph1_embed = agg_features1[:,0,:].unsqueeze(1)
        graph2_embed = agg_features2[:,0,:].unsqueeze(1)
        node_features1 = agg_features1[:,1:,:]
        node_features2 = agg_features2[:,1:,:]

        m0 = graph1_embed.transpose(1,2) * graph2_embed.transpose(1,2)

        h_a = self.tanh(self.W_v @ node_features1.transpose(1,2)) * self.tanh(self.W_mv @ m0)
        h_b = self.tanh(self.W_q @ node_features2.transpose(1,2)) * self.tanh(self.W_mq @ m0)

        alpha_a = self.W_hv @ h_a
        alpha_b = self.W_hq @ h_b

        if mask1 is not None:
            mask1 = mask1[:, 1:].unsqueeze(1)
            alpha_a = alpha_a.masked_fill(mask1 == 0, float('-inf'))
        if mask2 is not None:
            mask2 = mask2[:, 1:].unsqueeze(1)
            alpha_b = alpha_b.masked_fill(mask2 == 0, float('-inf'))

        alpha_a = self.softmax(alpha_a)
        alpha_b = self.softmax(alpha_b)

        D_a = self.tanh(alpha_a @ node_features1)
        D_b = self.tanh(alpha_b @ node_features2)

        D_a = D_a.squeeze(1)
        D_b = D_b.squeeze(1)

        return D_a, D_b


class MultiScaleLocalMotifEncoder(nn.Module):
    """Build FIMO-free local motif tokens from deterministic overlapping windows.

    ``scales=(2, 4, 8)`` creates fourteen local tokens at progressively finer
    resolutions.  A whole-protein token remains at position zero, preserving
    the token contract used by the original co-attention module.
    """

    def __init__(self, in_dim, scales=(2, 4, 8), overlap=0.5,
                 attn_hidden=128, pool_mix_init=0.5):
        super().__init__()
        scales = tuple(int(scale) for scale in scales)
        if not scales or any(scale <= 0 for scale in scales):
            raise ValueError(
                'motif_scales must contain positive integers, got {}'.format(scales)
            )
        if not 0.0 <= overlap < 1.0:
            raise ValueError(
                'motif_window_overlap must be in [0, 1), got {}'.format(overlap)
            )
        if not 0.0 <= pool_mix_init <= 1.0:
            raise ValueError(
                'motif_pool_mix must be in [0, 1], got {}'.format(pool_mix_init)
            )

        self.scales = scales
        self.overlap = float(overlap)
        self.n_local_motifs = sum(scales)
        self.content_score = nn.Sequential(
            nn.Linear(in_dim, attn_hidden),
            nn.Tanh(),
            nn.Linear(attn_hidden, 1, bias=False),
        )
        # Uniform attention is the stable, non-selective starting point.
        nn.init.zeros_(self.content_score[-1].weight)

        initial_mix = min(max(float(pool_mix_init), 1e-4), 1.0 - 1e-4)
        self.pool_mix_logit = nn.Parameter(torch.tensor(
            math.log(initial_mix / (1.0 - initial_mix))
        ))

        self.level_embedding = nn.Parameter(torch.zeros(len(scales), in_dim))
        level_ids = []
        for level, count in enumerate(scales):
            level_ids.extend([level] * count)
        self.register_buffer(
            'level_ids', torch.tensor(level_ids, dtype=torch.long), persistent=False
        )
        # Bound the resident GPU masks while retaining the common-length
        # speedup.  Without an eviction policy, every sequence length seen by
        # a long run remains cached for the lifetime of the model.
        self._window_mask_cache = OrderedDict()
        self._window_mask_cache_max_entries = 256

    def _window_mask(self, n_residues, target_device):
        key = (int(n_residues), target_device.type, target_device.index)
        cached = self._window_mask_cache.get(key)
        if cached is not None:
            self._window_mask_cache.move_to_end(key)
            return cached

        positions = torch.arange(n_residues, device=target_device).unsqueeze(0)
        masks = []
        for count in self.scales:
            width = max(
                float(n_residues) / count / (1.0 - self.overlap), 1.0
            )
            centers = (
                (torch.arange(count, device=target_device, dtype=torch.float32) + 0.5)
                * float(n_residues) / count
            )
            starts = torch.floor(centers - 0.5 * width).long().clamp(min=0)
            ends = torch.ceil(centers + 0.5 * width).long().clamp(max=n_residues)
            ends = torch.maximum(ends, starts + 1)
            masks.append(
                (positions >= starts.unsqueeze(1))
                & (positions < ends.unsqueeze(1))
            )

        mask = torch.cat(masks, dim=0)
        self._window_mask_cache[key] = mask
        if len(self._window_mask_cache) > self._window_mask_cache_max_entries:
            self._window_mask_cache.popitem(last=False)
        return mask

    def pool_one(self, features, return_attention=False):
        n_residues = features.shape[0]
        if n_residues == 0:
            raise ValueError('cannot build motif tokens for a protein with zero residues')

        window_mask = self._window_mask(n_residues, features.device)
        residue_score = self.content_score(features).squeeze(-1)
        logits = residue_score.unsqueeze(0).expand(self.n_local_motifs, -1)
        logits = logits.masked_fill(~window_mask, float('-inf'))
        attention = F.softmax(logits, dim=-1)

        attentive = attention @ features
        mean_weight = window_mask.to(features.dtype)
        mean_weight = mean_weight / mean_weight.sum(
            dim=-1, keepdim=True
        ).clamp_min(1.0)
        local_mean = mean_weight @ features

        mix = torch.sigmoid(self.pool_mix_logit)
        motifs = mix * attentive + (1.0 - mix) * local_mean
        motifs = motifs + self.level_embedding[self.level_ids]
        if return_attention:
            return motifs, attention, window_mask
        return motifs

    def forward(self, aa_features, batched_amino_graph):
        target_device = aa_features.device
        features_per_protein = split_real_residue_features(
            aa_features, batched_amino_graph
        )

        token_rows = []
        for features in features_per_protein:
            global_token = features.mean(dim=0, keepdim=True)
            motifs = self.pool_one(features)
            token_rows.append(torch.cat([global_token, motifs], dim=0))

        padded_features = torch.stack(token_rows, dim=0)
        padded_features = F.normalize(padded_features, p=2, dim=-1)
        padded_mask = torch.ones(
            padded_features.shape[:2], dtype=torch.bool, device=target_device
        )
        aux_loss = torch.zeros((), device=target_device)
        return padded_features, padded_mask, aux_loss


class LegacyMotifResidueCrossAttention(nn.Module):
    """Original integrated MRCA retained only for reproducibility.

    The primary ``motif2res`` mode lets each protein's motif tokens query the
    partner's residue tokens.  ``motif2motif`` and ``res2res`` are retained as
    controlled ablations.  This implementation changes LayerNorm and pooling
    even when the zero-initialized output projections are still zero, so it is
    no longer used by the formal profiles.
    """

    valid_modes = ('motif2res', 'motif2motif', 'res2res')

    def __init__(self, d_model,
                 d_common=MRCA_DEFAULTS['common_dim'],
                 n_heads=MRCA_DEFAULTS['n_heads'],
                 dropout=MRCA_DEFAULTS['dropout'],
                 mode=MRCA_DEFAULTS['mode'],
                 partner_source=MRCA_DEFAULTS['partner_source']):
        super().__init__()
        if mode not in self.valid_modes:
            raise ValueError(
                'mrca_mode must be one of {}, got {!r}'.format(
                    self.valid_modes, mode
                )
            )
        if partner_source not in ('partner', 'query'):
            raise ValueError(
                "mrca_partner_source must be 'partner' or 'query', got {!r}".format(
                    partner_source
                )
            )
        if d_common % n_heads != 0:
            raise ValueError('mrca_common_dim must be divisible by mrca_n_heads')

        self.mode = mode
        self.partner_source = partner_source
        self.q_a = nn.Linear(d_model, d_common)
        self.kv_b = nn.Linear(d_model, d_common)
        self.q_b = nn.Linear(d_model, d_common)
        self.kv_a = nn.Linear(d_model, d_common)
        self.attn_a = nn.MultiheadAttention(
            d_common, n_heads, dropout=dropout, batch_first=True
        )
        self.attn_b = nn.MultiheadAttention(
            d_common, n_heads, dropout=dropout, batch_first=True
        )
        self.out_a = nn.Linear(d_common, d_model)
        self.out_b = nn.Linear(d_common, d_model)
        nn.init.zeros_(self.out_a.weight)
        nn.init.zeros_(self.out_a.bias)
        nn.init.zeros_(self.out_b.weight)
        nn.init.zeros_(self.out_b.bias)
        self.norm_a = nn.LayerNorm(d_model)
        self.norm_b = nn.LayerNorm(d_model)
        self.imp_a = nn.Linear(d_model, 1, bias=False)
        self.imp_b = nn.Linear(d_model, 1, bias=False)

    def forward(self, agg_features1, agg_features2, res1, res2,
                motif_mask1, motif_mask2, res_mask1, res_mask2):
        if self.mode == 'motif2motif':
            q1, kv2, q_mask1 = agg_features1, agg_features2, motif_mask1
            q2, kv1, q_mask2 = agg_features2, agg_features1, motif_mask2
            kv_mask2, kv_mask1 = motif_mask2, motif_mask1
        elif self.mode == 'res2res':
            q1, kv2, q_mask1 = res1, res2, res_mask1
            q2, kv1, q_mask2 = res2, res1, res_mask2
            kv_mask2, kv_mask1 = res_mask2, res_mask1
        else:
            q1, kv2, q_mask1 = agg_features1, res2, motif_mask1
            q2, kv1, q_mask2 = agg_features2, res1, motif_mask2
            kv_mask2, kv_mask1 = res_mask2, res_mask1

        # This parameter-matched control removes all partner information while
        # retaining the same projections, attention blocks and pooling path.
        if self.partner_source == 'query':
            kv2, kv_mask2 = q1, q_mask1
            kv1, kv_mask1 = q2, q_mask2

        query_a = self.q_a(q1)
        partner_b = self.kv_b(kv2)
        attended_a, _ = self.attn_a(
            query_a,
            partner_b,
            partner_b,
            key_padding_mask=(~kv_mask2) if kv_mask2 is not None else None,
            need_weights=False,
        )
        enhanced_a = self.norm_a(q1 + self.out_a(attended_a))

        query_b = self.q_b(q2)
        partner_a = self.kv_a(kv1)
        attended_b, _ = self.attn_b(
            query_b,
            partner_a,
            partner_a,
            key_padding_mask=(~kv_mask1) if kv_mask1 is not None else None,
            need_weights=False,
        )
        enhanced_b = self.norm_b(q2 + self.out_b(attended_b))

        logits_a = self.imp_a(enhanced_a)
        if q_mask1 is not None:
            logits_a = logits_a.masked_fill(
                ~q_mask1.unsqueeze(-1), float('-inf')
            )
        weights_a = F.softmax(logits_a, dim=1)
        embedding_a = (weights_a * enhanced_a).sum(dim=1)

        logits_b = self.imp_b(enhanced_b)
        if q_mask2 is not None:
            logits_b = logits_b.masked_fill(
                ~q_mask2.unsqueeze(-1), float('-inf')
            )
        weights_b = F.softmax(logits_b, dim=1)
        embedding_b = (weights_b * enhanced_b).sum(dim=1)
        return embedding_a, embedding_b


class MotifResidueCrossAttention(nn.Module):
    """Baseline-preserving bidirectional motif-to-residue adapter.

    Only local motif tokens query real residues from the partner protein.  The
    two directions share parameters because PPI pairs have no intrinsic input
    order.  A zero-initialized scalar tanh gate injects the cross-attention
    correction into the local motifs; the global token and padding are kept
    unchanged.  Consequently, the module is an exact identity at
    initialization and the original co-attention remains the protein readout.
    """

    def __init__(self, d_model,
                 d_common=MRCA_DEFAULTS['common_dim'],
                 n_heads=MRCA_DEFAULTS['n_heads'],
                 dropout=MRCA_DEFAULTS['dropout'],
                 mode=MRCA_DEFAULTS['mode'],
                 partner_source=MRCA_DEFAULTS['partner_source']):
        super().__init__()
        if mode != 'motif2res':
            raise ValueError(
                "Residual MRCA supports only mrca_mode='motif2res'; "
                "use mrca_arch='legacy' for historical modes."
            )
        if partner_source not in ('partner', 'query'):
            raise ValueError(
                "mrca_partner_source must be 'partner' or 'query', got {!r}"
                .format(partner_source)
            )
        if d_common % n_heads != 0:
            raise ValueError('mrca_common_dim must be divisible by mrca_n_heads')

        self.mode = mode
        self.partner_source = partner_source

        # Separate normalizers respect the different motif/residue feature
        # distributions, while all directional attention weights are shared.
        # Normalization is confined to the new branch so the residual stream is
        # unchanged when the gate is zero.
        self.motif_norm = nn.LayerNorm(d_model)
        self.residue_norm = nn.LayerNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_common)
        self.kv_proj = nn.Linear(d_model, d_common)
        self.attn = nn.MultiheadAttention(
            d_common, n_heads, dropout=dropout, batch_first=True
        )
        self.out_proj = nn.Linear(d_common, d_model)

        # Do not also zero-initialize out_proj: with both factors at zero the
        # new branch would receive no gradient.  The scalar gate alone gives an
        # exact identity initialization.
        self.residual_gate = nn.Parameter(torch.zeros(()))
        self._last_stats = {}

    @staticmethod
    def _masked_rms(features, mask):
        if mask is None:
            return features.square().mean().sqrt()
        weights = mask.unsqueeze(-1).to(dtype=features.dtype)
        element_count = weights.sum() * features.shape[-1]
        return (
            (features.square() * weights).sum()
            / element_count.clamp_min(1.0)
        ).sqrt()

    def _direction(self, motifs, partner, motif_mask, partner_mask,
                   partner_is_motif=False):
        queries = self.q_proj(self.motif_norm(motifs))
        if partner_is_motif:
            partner_common = self.kv_proj(self.motif_norm(partner))
        else:
            partner_common = self.kv_proj(self.residue_norm(partner))
        attended, _ = self.attn(
            queries,
            partner_common,
            partner_common,
            key_padding_mask=(~partner_mask) if partner_mask is not None else None,
            need_weights=False,
        )
        correction = self.out_proj(attended)
        if motif_mask is not None:
            correction = correction * motif_mask.unsqueeze(-1).to(
                dtype=correction.dtype
            )
        return correction

    def forward(self, agg_features1, agg_features2, res1, res2,
                motif_mask1, motif_mask2, res_mask1, res_mask2):
        if agg_features1.shape[1] < 2 or agg_features2.shape[1] < 2:
            raise ValueError(
                'Residual MRCA requires one global token and at least one local motif.'
            )

        global1, motifs1 = agg_features1[:, :1], agg_features1[:, 1:]
        global2, motifs2 = agg_features2[:, :1], agg_features2[:, 1:]
        local_mask1 = motif_mask1[:, 1:] if motif_mask1 is not None else None
        local_mask2 = motif_mask2[:, 1:] if motif_mask2 is not None else None

        if self.partner_source == 'query':
            partner2, partner_mask2 = motifs1, local_mask1
            partner1, partner_mask1 = motifs2, local_mask2
            partner_is_motif = True
        else:
            partner2, partner_mask2 = res2, res_mask2
            partner1, partner_mask1 = res1, res_mask1
            partner_is_motif = False

        correction1 = self._direction(
            motifs1, partner2, local_mask1, partner_mask2,
            partner_is_motif=partner_is_motif,
        )
        correction2 = self._direction(
            motifs2, partner1, local_mask2, partner_mask1,
            partner_is_motif=partner_is_motif,
        )

        gate = torch.tanh(self.residual_gate)
        update1 = gate * correction1
        update2 = gate * correction2
        refined1 = torch.cat([global1, motifs1 + update1], dim=1)
        refined2 = torch.cat([global2, motifs2 + update2], dim=1)

        with torch.no_grad():
            base_rms = 0.5 * (
                self._masked_rms(motifs1, local_mask1)
                + self._masked_rms(motifs2, local_mask2)
            )
            update_rms = 0.5 * (
                self._masked_rms(update1, local_mask1)
                + self._masked_rms(update2, local_mask2)
            )
            self._last_stats = {
                'gate': gate.detach(),
                'residual_ratio': (
                    update_rms / base_rms.clamp_min(1.0e-8)
                ).detach(),
            }
        return refined1, refined2

    def last_stats(self):
        return dict(self._last_stats)


class Pair_wise_Encoder(torch.nn.Module):
    def __init__(self, param):
        super().__init__()
        self.modality = param['modality']
        self.cuda_empty_cache_interval = int(
            param.get('cuda_empty_cache_interval', 0)
        )
        self.cuda_memory_log_interval = int(
            param.get('cuda_memory_log_interval', 0)
        )

        if self.modality == 'all':
            self.modals = ['seq', 'struct', 'func']
        else:
            self.modals = self.modality.split('_')

        self.amino_gnn_model_dict = nn.ModuleDict()
        for m in self.modals:
            self.amino_gnn_model_dict[m] = HGNN(param, m).to(device)

        self.edge_gate_mode = param.get('edge_gate_mode', 'none')
        if self.edge_gate_mode == 'none':
            self.edge_gate = None
        else:
            self.edge_gate = ResidueEdgeGate(param, self.modals)

        if len(self.modals) == 1:
            self.emb_dim = param[f'protein_emb_dim_{self.modals[0]}']
        else:
            self.emb_dim = sum([param[f'protein_emb_dim_{m}'] for m in self.modals])

        self.score_dim = self.emb_dim
        self.co_attn_dim = param['co_attn_dim']
        self.proja = nn.Linear(self.score_dim, self.score_dim, bias=False)
        self.projb = nn.Linear(self.score_dim, self.score_dim, bias=False)
        self.co_attn = CoAttentionNetwork(self.score_dim, self.co_attn_dim)

        self.motif_encoder = param.get('motif_encoder', 'fimo')
        if self.motif_encoder not in ('fimo', 'multiscale'):
            raise ValueError("motif_encoder must be 'fimo' or 'multiscale'")
        self.multiscale_motif = None
        if self.motif_encoder == 'multiscale':
            raw_scales = param.get('motif_scales', '2,4,8')
            if isinstance(raw_scales, str):
                scales = tuple(
                    int(value.strip()) for value in raw_scales.split(',')
                    if value.strip()
                )
            else:
                scales = tuple(int(value) for value in raw_scales)
            self.multiscale_motif = MultiScaleLocalMotifEncoder(
                in_dim=self.emb_dim,
                scales=scales,
                overlap=float(param.get('motif_window_overlap', 0.5)),
                attn_hidden=int(param.get('motif_attn_hidden', 128)),
                pool_mix_init=float(param.get('motif_pool_mix', 0.5)),
            )

        self.use_mrca = bool(param.get(
            'use_mrca', param.get('use_motif_res_cross_attn', 0)
        ))
        self.mrca_arch = param.get('mrca_arch', MRCA_DEFAULTS['arch'])
        if self.mrca_arch not in ('residual', 'legacy'):
            raise ValueError("mrca_arch must be 'residual' or 'legacy'")
        self.mrca = None
        if self.use_mrca:
            mrca_class = (
                LegacyMotifResidueCrossAttention
                if self.mrca_arch == 'legacy'
                else MotifResidueCrossAttention
            )
            self.mrca = mrca_class(
                d_model=self.emb_dim,
                d_common=int(param.get(
                    'mrca_common_dim', MRCA_DEFAULTS['common_dim']
                )),
                n_heads=int(param.get(
                    'mrca_n_heads', MRCA_DEFAULTS['n_heads']
                )),
                dropout=float(param.get(
                    'mrca_dropout', MRCA_DEFAULTS['dropout']
                )),
                mode=param.get('mrca_mode', MRCA_DEFAULTS['mode']),
                partner_source=param.get(
                    'mrca_partner_source', MRCA_DEFAULTS['partner_source']
                ),
            )

    def _compute_aa_features(self, batched_amino_graph):
        edge_weights_by_modal = None
        if self.edge_gate is not None:
            edge_weights_by_modal = self.edge_gate(batched_amino_graph)

        relation_graphs = None
        if any(
            hgnn.relation_router_mode == 'protein'
            for hgnn in self.amino_gnn_model_dict.values()
        ):
            relation_graphs = {
                relation: batched_amino_graph[
                    ('amino_acid', relation, 'amino_acid')
                ]
                for relation in HGNN.relation_names
            }

        modal_representations = []
        for modal in self.modals:
            modal_edge_weights = None
            if edge_weights_by_modal is not None:
                modal_edge_weights = edge_weights_by_modal[modal]
            modal_representations.append(
                self.amino_gnn_model_dict[modal](
                    batched_amino_graph,
                    modal,
                    modal_edge_weights,
                    relation_graphs=relation_graphs,
                )
            )

        if len(self.modals) == 1:
            return modal_representations[0]
        return torch.concat(modal_representations, dim=-1)

    @staticmethod
    def _pad_residue_features(aa_features, batched_amino_graph):
        features_per_protein = split_real_residue_features(
            aa_features, batched_amino_graph
        )
        per_protein_sizes = [
            features.shape[0] for features in features_per_protein
        ]
        padded = torch.nn.utils.rnn.pad_sequence(
            features_per_protein, batch_first=True, padding_value=0.0
        )
        positions = torch.arange(
            padded.shape[1], device=aa_features.device
        ).unsqueeze(0)
        sizes = torch.tensor(
            per_protein_sizes, device=aa_features.device
        ).unsqueeze(1)
        return padded, positions < sizes

    def amino_graph_message_passing_and_merged_to_segment(
            self, batched_amino_graph, global_motif_to_aa_mapping_matrix,
            motif_batch_list, aa_features=None):
        if aa_features is None:
            aa_features = self._compute_aa_features(batched_amino_graph)

        if self.multiscale_motif is not None:
            aggregate, mask, _ = self.multiscale_motif(
                aa_features, batched_amino_graph
            )
            return aggregate, mask

        all_segment_features = torch.sparse.mm(global_motif_to_aa_mapping_matrix, aa_features)
        all_segment_features = F.normalize(all_segment_features, p=2, dim=1)
        segment_feature_list = torch.split(all_segment_features, motif_batch_list.tolist())

        padded_segment_features = torch.nn.utils.rnn.pad_sequence(segment_feature_list, batch_first=True, padding_value=0)
        padded_mask = (padded_segment_features == 0).all(dim=-1).to(device)

        agg_features = padded_segment_features
        agg_mask = ~padded_mask
        return agg_features, agg_mask

    def encoding(self, batched_amino_graph1, batched_amino_graph2, batched_motif_to_aa_mapping_matrix1_list, batched_motif_to_aa_mapping_matrix2_list):
        if self.edge_gate is not None:
            self.edge_gate.begin_batch()

        aa_features1 = self._compute_aa_features(batched_amino_graph1)
        aa_features2 = self._compute_aa_features(batched_amino_graph2)

        if self.motif_encoder == 'fimo':
            global_motif_to_aa_mapping_matrix1, motif_batch_list1 = get_global_mapping_matrix(batched_motif_to_aa_mapping_matrix1_list)
            global_motif_to_aa_mapping_matrix2, motif_batch_list2 = get_global_mapping_matrix(batched_motif_to_aa_mapping_matrix2_list)
        else:
            global_motif_to_aa_mapping_matrix1, motif_batch_list1 = None, None
            global_motif_to_aa_mapping_matrix2, motif_batch_list2 = None, None

        concated_segment_features1, segment_mask1 = self.amino_graph_message_passing_and_merged_to_segment(
            batched_amino_graph1, global_motif_to_aa_mapping_matrix1,
            motif_batch_list1, aa_features1
        )
        concated_segment_features2, segment_mask2 = self.amino_graph_message_passing_and_merged_to_segment(
            batched_amino_graph2, global_motif_to_aa_mapping_matrix2,
            motif_batch_list2, aa_features2
        )

        concated_segment_features1 = self.proja(concated_segment_features1)
        concated_segment_features2 = self.projb(concated_segment_features2)

        if self.mrca is not None:
            residue_features1, residue_mask1 = self._pad_residue_features(
                aa_features1, batched_amino_graph1
            )
            residue_features2, residue_mask2 = self._pad_residue_features(
                aa_features2, batched_amino_graph2
            )
            mrca_outputs = self.mrca(
                concated_segment_features1,
                concated_segment_features2,
                residue_features1,
                residue_features2,
                segment_mask1,
                segment_mask2,
                residue_mask1,
                residue_mask2,
            )
            if self.mrca_arch == 'legacy':
                D_a, D_b = mrca_outputs
            else:
                refined_features1, refined_features2 = mrca_outputs
                D_a, D_b = self.co_attn(
                    refined_features1, refined_features2,
                    segment_mask1, segment_mask2
                )
        else:
            D_a, D_b = self.co_attn(
                concated_segment_features1, concated_segment_features2,
                segment_mask1, segment_mask2
            )
        return D_a, D_b

    def set_edge_gate_epoch(self, epoch):
        if self.edge_gate is not None:
            self.edge_gate.set_epoch(epoch)

    def edge_gate_regularization(self):
        if self.edge_gate is None:
            return next(self.parameters()).new_zeros(())
        return self.edge_gate.regularization_loss()

    def edge_gate_mean_regularization(self):
        if self.edge_gate is None:
            return next(self.parameters()).new_zeros(())
        return self.edge_gate.mean_regularization_loss()

    def edge_gate_stats(self):
        if self.edge_gate is None:
            return {}
        return self.edge_gate.last_stats()

    def relation_router_stats(self):
        stats = {}
        for modal in self.modals:
            stats.update(
                self.amino_gnn_model_dict[modal].relation_router_stats()
            )
        return stats

    def mrca_stats(self):
        if self.mrca is None or not hasattr(self.mrca, 'last_stats'):
            return {}
        return self.mrca.last_stats()

class Pair_wise_Classifier_model(torch.nn.Module):
    def __init__(self, param):
        super().__init__()
        self.pair_wise_encoder = Pair_wise_Encoder(param)

        self.n_rel = param['output_dim']
        pred_dim = 2 * self.pair_wise_encoder.score_dim
        self.dropout_linear = nn.Linear(pred_dim, pred_dim)
        self.W_final = MLP(pred_dim, int(pred_dim/2), self.n_rel)

    def forward(self, batched_amino_graph1, batched_amino_graph2, batched_motif_to_aa_mapping_matrix1_list, batched_motif_to_aa_mapping_matrix2_list):
        D_a, D_b = self.pair_wise_encoder.encoding(batched_amino_graph1, batched_amino_graph2, batched_motif_to_aa_mapping_matrix1_list, batched_motif_to_aa_mapping_matrix2_list)

        pred = torch.cat([D_a, D_b], dim=1)
        pred = F.dropout(F.relu(self.dropout_linear(pred)), p=0.5, training=self.training)
        scores = self.W_final(pred)
        return scores

    def set_edge_gate_epoch(self, epoch):
        self.pair_wise_encoder.set_edge_gate_epoch(epoch)

    def edge_gate_regularization(self):
        return self.pair_wise_encoder.edge_gate_regularization()

    def edge_gate_mean_regularization(self):
        return self.pair_wise_encoder.edge_gate_mean_regularization()

    def edge_gate_stats(self):
        return self.pair_wise_encoder.edge_gate_stats()

    def relation_router_stats(self):
        return self.pair_wise_encoder.relation_router_stats()

    def mrca_stats(self):
        return self.pair_wise_encoder.mrca_stats()
