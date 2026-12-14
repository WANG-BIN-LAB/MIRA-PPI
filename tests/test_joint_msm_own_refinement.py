import unittest
import torch

from joint_msm_own_refinement import JointEncoder, joint_model
from utils import capture_rng, rng_hash
from components import MeanPoolMSM, OwnResidueMRCA, pair_model
from components import NoPartnerRefinement


class JointChecks(unittest.TestCase):
    @staticmethod
    def cfg():
        return dict(modality='all', prot_seq_emb_dim=5, prot_struct_emb_dim=4,
            prot_func_emb_dim=3, protein_emb_dim_seq=2, protein_emb_dim_struct=2,
            protein_emb_dim_func=2, amino_gnn_layers_seq=1, amino_gnn_layers_struct=1,
            amino_gnn_layers_func=1, dropout_ratio=0., co_attn_dim=4, output_dim=7,
            motif_encoder='multiscale', use_mrca=1, mrca_common_dim=8,
            mrca_n_heads=2, mrca_dropout=0., relation_router_mode='none',
            encoder_mode='scratch', ckpt_path='', init_checkpoint=None)

    def test_components_preserve_mean_msm_public_initialization_and_rng(self):
        torch.manual_seed(1111)
        base = pair_model(dict(self.cfg(), use_mrca=0, pooling_variant='msm_mean'))
        entry = rng_hash(capture_rng())
        torch.manual_seed(1111)
        joint = joint_model(self.cfg())
        self.assertEqual(entry, rng_hash(capture_rng()))
        for name, value in base.state_dict().items():
            torch.testing.assert_close(value, joint.state_dict()[name], atol=0, rtol=0)
        encoder = joint.pair_wise_encoder
        self.assertIsInstance(encoder, JointEncoder)
        self.assertIsInstance(encoder.multiscale_motif, MeanPoolMSM)
        self.assertIsInstance(encoder.mrca, OwnResidueMRCA)
        self.assertIsInstance(encoder.refinement_readout, NoPartnerRefinement)
        self.assertEqual(float(encoder.mrca.residual_gate), 0.)

    def test_joint_chain_has_live_gradients_and_uses_own_residues(self):
        torch.manual_seed(42)
        enc = joint_model(self.cfg()).pair_wise_encoder.double().eval()
        enc.mrca.residual_gate.data.fill_(.3)
        left = torch.randn(31, 6, dtype=torch.double, requires_grad=True)
        right = torch.randn(29, 6, dtype=torch.double, requires_grad=True)
        def tokens(x):
            local = enc.multiscale_motif.pool_one(x)
            return torch.cat((x.mean(0, keepdim=True), local), 0).unsqueeze(0)
        a, b = enc.proja(tokens(left)), enc.projb(tokens(right))
        r1, r2 = left.unsqueeze(0), right.unsqueeze(0)
        masks = [torch.ones(1, 15, dtype=torch.bool)] * 2 + [
            torch.ones(1, 31, dtype=torch.bool), torch.ones(1, 29, dtype=torch.bool)]
        x, y = enc.mrca(a, b, r1, r2, *masks)
        torch.testing.assert_close(x[:, :1], a[:, :1], atol=0, rtol=0)
        changed, _ = enc.mrca(a, b, r1, r2 + 10, *masks)
        torch.testing.assert_close(changed, x, atol=0, rtol=0)
        out1, out2 = enc.refinement_readout(x, y, r1, r2, *masks)
        loss = (out1 * torch.randn_like(out1)).sum() + (out2 * torch.randn_like(out2)).sum()
        loss.backward()
        for value in (left.grad, right.grad, enc.mrca.residual_gate.grad,
                      enc.mrca.q_proj.weight.grad, enc.refinement_readout.out_a.weight.grad):
            self.assertIsNotNone(value)
            self.assertTrue(torch.isfinite(value).all())
            self.assertGreater(float(value.abs().sum()), 0.)

    def test_task_checkpoint_initialization_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'from scratch'):
            joint_model(dict(self.cfg(), init_checkpoint='author.pth'))


if __name__ == '__main__': unittest.main()
