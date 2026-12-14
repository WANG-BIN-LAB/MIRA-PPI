import copy
import torch
from torch import nn
from torch.nn import functional as F
from Classifier_model import (MultiScaleLocalMotifEncoder, MotifResidueCrossAttention,
                              Pair_wise_Classifier_model)

class MeanPoolMSM(MultiScaleLocalMotifEncoder):
    def pool_one(self, features, return_attention=False):
        mask = self._window_mask(features.shape[0], features.device)
        weights = mask.to(features.dtype)
        weights = weights / weights.sum(-1, keepdim=True).clamp_min(1)
        tokens = weights @ features + self.level_embedding[self.level_ids]
        return (tokens, weights, mask) if return_attention else tokens

class OwnResidueMRCA(MotifResidueCrossAttention):
    def forward(self, a, b, res1, res2, mask1, mask2, rmask1, rmask2):
        # The base layer reads the opposite branch. This wrapper
        # exchanges only the residue arguments to read true own residues.
        assert self.partner_source == 'partner'
        return super().forward(a, b, res2, res1, mask1, mask2, rmask2, rmask1)

def pair_model(config):
    model = Pair_wise_Classifier_model(config)
    encoder = model.pair_wise_encoder
    variant = config['pooling_variant']
    if variant == 'msm_mean':
        encoder.multiscale_motif.__class__ = MeanPoolMSM
        del encoder.multiscale_motif.content_score
        del encoder.multiscale_motif.pool_mix_logit
        # The unchanged historical trainer logs this attribute. A fixed finite
        # buffer reports an effectively zero attentive mix; forward is exactly
        # the masked mean and no mixing parameter is trained.
        encoder.multiscale_motif.register_buffer('pool_mix_logit', torch.tensor(-80.))
    else:
        raise ValueError('Expected msm_mean')
    return model

class NoPartnerRefinement(nn.Module):
    """Token-wise bottleneck residual + identical post-LN/importance pooling.

    Width is chosen only by parameter count, never by validation performance.
    All counted parameters participate in forward; no inactive padding tensors.
    """
    def __init__(self, reference, width):
        super().__init__()
        dim = reference.norm_a.normalized_shape[0]
        self.width = width
        self.down_a, self.down_b = nn.Linear(dim, width), nn.Linear(dim, width)
        self.out_a, self.out_b = nn.Linear(width, dim), nn.Linear(width, dim)
        for layer in (self.out_a, self.out_b):
            nn.init.zeros_(layer.weight); nn.init.zeros_(layer.bias)
        self.dropout = nn.Dropout(reference.attn_a.dropout)
        self.norm_a, self.norm_b = copy.deepcopy(reference.norm_a), copy.deepcopy(reference.norm_b)
        self.imp_a, self.imp_b = copy.deepcopy(reference.imp_a), copy.deepcopy(reference.imp_b)

    def forward(self, a, b, r1, r2, m1, m2, rm1, rm2):
        left = self.norm_a(a + self.out_a(self.dropout(F.relu(self.down_a(a)))))
        right = self.norm_b(b + self.out_b(self.dropout(F.relu(self.down_b(b)))))
        def pool(x, mask, importance):
            logits = importance(x)
            if mask is not None: logits = logits.masked_fill(~mask[..., None], float('-inf'))
            return (F.softmax(logits, dim=1)*x).sum(1)
        return pool(left,m1,self.imp_a), pool(right,m2,self.imp_b)

def branch_control(reference, variant):
    if variant != 'refinement': raise ValueError(variant)
    dim = reference.norm_a.normalized_shape[0]
    budget = sum(p.numel() for p in reference.parameters())
    # Two D->r->D branches plus two LayerNorms and two importance projections.
    width = min(range(1,65),key=lambda r: abs((4*dim*r+2*r+8*dim)-budget))
    return NoPartnerRefinement(reference, width)
