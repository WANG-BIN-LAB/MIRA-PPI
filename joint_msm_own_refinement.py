"""MIRA-PPI model factory for direct interaction typing."""
from Classifier_model import Pair_wise_Encoder, LegacyMotifResidueCrossAttention
from components import branch_control
from utils import capture_rng, restore_rng
from components import OwnResidueMRCA, pair_model as mean_msm_model


class JointEncoder(Pair_wise_Encoder):
    """Exact-mean MSM -> gated own residues -> refinement/importance pooling.

    The refinement replaces the original co-attention readout. The residual
    MRCA still updates local tokens and preserves the global token. Both are
    executed in this forward, rather than occupying the same module slot.
    """
    def encoding(self, graph1, graph2, maps1, maps2):
        aa1, aa2 = self._compute_aa_features(graph1), self._compute_aa_features(graph2)
        tokens1, mask1 = self.amino_graph_message_passing_and_merged_to_segment(
            graph1, None, None, aa1)
        tokens2, mask2 = self.amino_graph_message_passing_and_merged_to_segment(
            graph2, None, None, aa2)
        tokens1, tokens2 = self.proja(tokens1), self.projb(tokens2)
        res1, rmask1 = self._pad_residue_features(aa1, graph1)
        res2, rmask2 = self._pad_residue_features(aa2, graph2)
        refined1, refined2 = self.mrca(tokens1, tokens2, res1, res2,
            mask1, mask2, rmask1, rmask2)
        return self.refinement_readout(refined1, refined2, res1, res2,
            mask1, mask2, rmask1, rmask2)


def joint_model(config):
    if config['motif_encoder'] != 'multiscale':
        raise ValueError('The joint model requires MSM')
    if config.get('relation_router_mode', 'none') != 'none' or config.get('edge_gate_mode', 'none') != 'none':
        raise ValueError('Router and EdgeGate are outside this experiment')
    if config.get('encoder_mode') != 'scratch' or config.get('ckpt_path') or config.get('init_checkpoint') is not None:
        raise ValueError('Only task networks trained from scratch are supported')
    # Construct the unchanged exact-mean MSM first, preserving its public head
    # initialization and training RNG entry when adding the two components.
    model = mean_msm_model(dict(config, pooling_variant='msm_mean', use_mrca=0,
        use_motif_res_cross_attn=0))
    encoder = model.pair_wise_encoder
    entry = capture_rng()
    try:
        encoder.mrca = OwnResidueMRCA(encoder.emb_dim,
            d_common=config['mrca_common_dim'], n_heads=config['mrca_n_heads'],
            dropout=config['mrca_dropout'], mode='motif2res', partner_source='partner')
        template = LegacyMotifResidueCrossAttention(encoder.emb_dim,
            d_common=8, n_heads=2, dropout=.4, mode='motif2res', partner_source='partner')
        # Same existing refinement factory: width by parameter budget only.
        encoder.refinement_readout = branch_control(template, 'refinement')
        encoder.use_mrca, encoder.mrca_arch = True, 'residual'
        encoder.__class__ = JointEncoder
    finally:
        restore_rng(entry)
    return model
