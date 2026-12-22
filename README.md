# GSCBench

**English** | [简体中文](README_CN.md)

> We are reviewing the benchmark code and will republish it here once the checks are complete. The [GSCBench dataset](https://huggingface.co/datasets/ush3r/GSCbench) remains publicly available.

## Dataset

GSCBench covers 5,523 graphs across 11 collections. For each of 1,903,452 graph pairs, we provide the exact graph edit distance (GED), an optimal node alignment, and the recorded solver runtime.

[Download the data](https://huggingface.co/datasets/ush3r/GSCbench/tree/main) · [File formats and usage](https://huggingface.co/datasets/ush3r/GSCbench#files-and-schema)

The JSONL files can be used independently of the benchmark code. PyTorch bundles are also available.

## Citation

[Revisiting the Generalization of Neural Graph Edit Distance Models](https://arxiv.org/abs/2610.04644)

```bibtex
@article{liu2026revisiting,
  title={Revisiting the Generalization of Neural Graph Edit Distance Models},
  author={Liu, Zhouyang and Liu, Ning and Chen, Yixin and He, Jiezhong and Li, Dongsheng},
  journal={arXiv preprint arXiv:2610.04644},
  year={2026},
  url={https://arxiv.org/abs/2610.04644}
}
```
