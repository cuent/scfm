# SCFM: Structured Coupling for Flow Matching

For the experiments in the paper, we use backbone implementations from
[facebookresearch/flow_matching](https://github.com/facebookresearch/flow_matching)
for UNet, [willisma/sit](https://github.com/willisma/sit) for SiT, and
[facebookresearch/dit](https://github.com/facebookresearch/dit) for DiT.

## Install

```bash
git clone git@github.com:cuent/scfm.git
cd scfm
pip install -e .
```

## Quick Start

Train the default MNIST model:

```bash
python train.py --config config/setup_mnist.yaml
```

Run a short smoke test:

```bash
python train.py \
  --config config/setup_mnist.yaml \
  --set train.max_epochs=5 model.compile=false
```

## Citation

```bibtex
@misc{sumba2026structuredcouplingflowmatching,
  title={Structured Coupling for Flow Matching},
  author={Sumba, Xavier and Balsells-Rodas, Carles and Li, Yingzhen},
  year={2026},
  eprint={2605.07676},
  archivePrefix={arXiv},
  url={https://arxiv.org/abs/2605.07676}
}
```
