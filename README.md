# DNMPL
## Dual-Negative Multimodal Prompt Learning for Few-Shot Out-of-Distribution Detection

**Accepted to AAAI 2027.**

Jiahuang Yang, Chun Zhou, Yuhao Wang, Zhiguo Long, Zhengchun Zhou, Hua Meng

DNMPL models negative evidence in both visual and semantic spaces. Starting
from a MaPLe-adapted CLIP model, it learns a positive ID-aligned visual branch
and a gradient-reversed negative visual branch. Confusion-guided negative
semantics (CGNS) are derived from ID predictions. Four visual–semantic
interactions jointly produce the OOD score.

This repository contains the ImageNet-1K implementation, including training,
evaluation, three fixed 16-shot split PKLs, and three-seed aggregation.
Dataset images and trained model weights are not included.

## Results

Results reported in the paper with ImageNet-1K as ID and 16 labeled training
images per class. Entries are FPR95↓ / AUROC↑ (%), averaged over three seeds.
The baseline results were reproduced by us under our experimental setup,
including the fixed few-shot splits (PKL files) and random seeds, rather than
copied from the original papers. They may therefore differ from the originally
reported results. Baseline implementations are not included in this repository.

|Method|Standard|Near-OOD|Far-OOD|
|---|---|---|---|
|LoCoOp|28.38 / 93.32|80.67 / 70.23|30.68 / 92.92|
|FA|26.07 / 93.66|69.73 / 77.63|23.66 / 94.43|
|OSPCoOp|24.54 / 94.68|85.60 / 67.57|31.95 / 93.13|
|**DNMPL**|**22.53 / 95.09**|**64.92 / 81.02**|**19.56 / 95.85**|

Standard: iNaturalist, SUN, Places, Textures.
Near-OOD: SSB-Hard, NINCO.
Far-OOD: iNaturalist, Textures, OpenImage-O.
DNMPL achieves 72.47% ImageNet-1K classification accuracy.

## Included files

```text
.
├── train.py                         # positive and negative visual training
├── evaluate.py                      # CGNS construction and OOD evaluation
├── trainers/dnmpl.py                # DNMPL model and trainer
├── utils/
│   ├── cgns.py                      # confusion-guided concept selection
│   ├── scoring.py                   # four-interaction OOD score
│   ├── detection_util.py            # AUROC and FPR95
│   └── train_eval_util.py            # ImageNet/OOD data loaders
├── configs/                          # fixed ViT-B/16 16-shot setting
├── splits/imagenet_1k_16shot/        # the three fixed 16-shot splits
├── scripts/                          # train, evaluate, and aggregate wrappers
└── tests/                            # synthetic arithmetic checks
```

## 1. Environment

The reference environment uses Python 3.10, PyTorch 2.3.1, torchvision
0.18.1, and CUDA 12.1:

```bash
conda env create -f environment.yml
conda activate dnmpl
```

Install Dassl.pytorch at the version used by this package:

```bash
git clone https://github.com/KaiyangZhou/Dassl.pytorch.git
git -C Dassl.pytorch checkout c61a1b570ac6333bd50fb5ae06aea59002fb20bb
python -m pip install -e Dassl.pytorch
```

## 2. Data

Use [ImageNet-1K](https://www.image-net.org/) for ID training and validation.
Standard datasets cover diverse semantic shifts; SSB-Hard and NINCO contain
challenging near-ID categories. Use the benchmark subsets rather than the full
source collections. Dataset preparation resources are available in
[OpenOOD](https://github.com/Jingkang50/OpenOOD). Prepare the files as follows:

```text
<DATA_ROOT>/
└── imagenet/
    ├── classnames.txt
    ├── train/<synset>/*.JPEG
    ├── val/<synset>/*.JPEG
    └── split_fewshot/

<OOD_ROOT>/
├── inaturalist/
├── SUN/
├── Places/
├── texture/
├── ssb_hard/
├── ninco/
└── openimage_o/
```

Copy and verify the supplied 16-shot splits:

```bash
mkdir -p <DATA_ROOT>/imagenet/split_fewshot
cp datasets/imagenet_classnames.txt <DATA_ROOT>/imagenet/classnames.txt
cp splits/imagenet_1k_16shot/shot_16-seed_*.pkl \
  <DATA_ROOT>/imagenet/split_fewshot/
(cd splits/imagenet_1k_16shot && sha256sum -c SHA256SUMS)
```

Each split contains 16 images for every ImageNet-1K class and stores only
portable paths relative to `<DATA_ROOT>/imagenet`.

The original main-table setting uses 16-shot training splits and the 50,000
labeled ImageNet validation images for CGNS construction and ID evaluation.

## 3. Train

```bash
export DATA_ROOT=/path/to/data
export OUTPUT_ROOT=./outputs
export GPU=0

for SEED in 1 2 3; do
  SEED=$SEED bash scripts/train_16shot.sh
done
```

## 4. Evaluate

```bash
export DATA_ROOT=/path/to/data
export OOD_ROOT=/path/to/ood_data
export OUTPUT_ROOT=./outputs
export GPU=0

for SEED in 1 2 3; do
  SEED=$SEED \
  CHECKPOINT="$OUTPUT_ROOT/imagenet_16shot_seed$SEED/DNMPL/checkpoint_selected" \
    bash scripts/eval_16shot.sh
done

python scripts/aggregate_3seeds.py \
  "$OUTPUT_ROOT/eval_seed1" \
  "$OUTPUT_ROOT/eval_seed2" \
  "$OUTPUT_ROOT/eval_seed3" \
  --output-dir "$OUTPUT_ROOT/aggregate_3seeds"
```

## Acknowledgments

Our implementation builds upon CLIP, MaPLe, and Dassl.pytorch. We also thank
the authors and maintainers of OpenOOD, NegLabel, and CSP for their open-source
contributions to OOD detection.

- [CLIP](https://github.com/openai/CLIP)
- [MaPLe](https://github.com/muzairkhattak/multimodal-prompt-learning)
- [Dassl.pytorch](https://github.com/KaiyangZhou/Dassl.pytorch)
- [OpenOOD](https://github.com/Jingkang50/OpenOOD)
- [NegLabel](https://github.com/tmlr-group/NegLabel)
- [CSP](https://github.com/MengyuanChen21/NeurIPS2024-CSP)

## Citation

If you find DNMPL useful, please cite:

```bibtex
@inproceedings{yang2027dnmpl,
  title     = {{DNMPL}: Dual-Negative Multimodal Prompt Learning for Few-Shot Out-of-Distribution Detection},
  author    = {Yang, Jiahuang and Zhou, Chun and Wang, Yuhao and Long, Zhiguo and Zhou, Zhengchun and Meng, Hua},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## License

This project is licensed under the [MIT License](LICENSE).
Third-party components retain their original licenses; see
[Third-Party Notices](THIRD_PARTY_NOTICES.md).
