# Source acknowledgments

MIRA-PPI adapts residue graph encoders, the pair classifier, graph construction and batching utilities from [MMM-PPI](https://github.com/yzf-code/MMM-PPI) by Zaifei Yang, Samuel Ping-Man Choi and James Kwok ([paper](https://proceedings.mlr.press/v306/yang26j.html)). These adaptations appear in `Classifier_model.py`, `dataloader.py` and `utils.py`.

The joint model combines multiscale pooling, gated attention to the same protein's residues and a partner-independent refinement readout. The standalone runner is designed for the direct pair task. It omits the downstream interaction-network stage.

The [processed datasets](https://huggingface.co/datasets/yzf1102/MMM-PPI) and the [earlier SHS files](https://github.com/lvguofeng/GNN_PPI) are distributed separately by their respective providers. No data, pretrained weights or trained checkpoints are bundled. Consult the original sources for applicable terms. This notice does not grant a separate license to third-party materials.
