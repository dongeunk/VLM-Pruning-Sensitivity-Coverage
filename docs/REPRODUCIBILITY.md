# Reproducibility

## Aggregate verification on any machine

The local publication candidate packages aggregate CSVs and a standard-library command. From the candidate root, point the verifier at any directory containing the four supplied CSVs.

```cmd
python scripts\verify_results.py --results results
```

The aggregate verifier recomputes Full-relative means and checks stored comparison point estimates, spatial denominators and independent sample coverage. Image-cluster intervals require the archived per-question profiles. Local image-backed case figures require the original images and are kept outside the candidate package.

## Archived experiment environment

Windows 11, Python 3.11.15, PyTorch 2.13.0+cu126, CUDA build 12.6, Transformers 5.15.1, Pillow 12.3.0, NumPy 2.4.6, SciPy 1.17.1 and Matplotlib 3.11.1 were used in the recorded environment. The GPU was a GTX 1660 SUPER (compute capability 7.5). Use compatible PyTorch/CUDA packages for a different device. Original checks use the standard-library unittest runner. Model checkpoints must be obtained from their original source under their applicable terms. [Pinned checkpoint](https://huggingface.co/llava-hf/llava-onevision-qwen2-0.5b-ov-hf/tree/74dd0bf867a4cda7950c17663794267c60cf4b40)

## Archived GPU replay

The original run uses path- and hash-locked manifests and local evaluator snapshots. This candidate provides portable selector unit tests and aggregate verification. The original image-conditioned pipeline needs a separate path migration and clean GPU validation.

Official resources for independently obtaining the datasets are linked below. The locked main manifest digest is recorded in the local Phase 9-E verification record. No datasets or model weights are redistributed with the candidate. [POPE](https://github.com/RUCAIBox/POPE) · [GQA](https://cs.stanford.edu/~dorarad/gqa/download.html) · [TextVQA](https://textvqa.org/dataset/) · [COCO](https://cocodataset.org/)

