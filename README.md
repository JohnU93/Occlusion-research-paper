# Object recognition under occlusion with Swin Transformers

Experiments on how Swin-B recognizes partially visible objects. The IRUO experiments use object crops derived from OVIS and compare accuracy across three levels of natural occlusion. The Oxford-IIIT Pet experiments test how the same families of model changes respond to artificial occlusion with different block sizes and coverage levels.

## Setup

From this repository's root, activate your PyTorch environment and run:

```sh
python -m pip install -r requirements.txt
python experiment.py --help
```

The requirements list names the imported packages. Exact versions from the original training environment were unavailable. For GPU training, use a compatible torch and torchvision installation.

## IRUO

Point `--root` to the prepared IRUO directory. It must contain `images/` with the cropped images and `annos_author_audit/` with `train0.txt`, `val0.txt`, `val1.txt`, and `val2.txt`. Each list row contains a crop path relative to images/ followed by its integer class label. The supplied experiments start with these prepared inputs. The raw OVIS annotation JSON alone cannot recreate them with this package.

Example for an existing Windows dataset:

```bat
python iruo/baseline.py check --root C:\OVIS\IRUO
python experiment.py iruo train baseline --root C:\OVIS\IRUO
python experiment.py iruo eval baseline --root C:\OVIS\IRUO
python experiment.py iruo train attention --root C:\OVIS\IRUO
python experiment.py iruo eval attention --root C:\OVIS\IRUO
```

| Experiment | Training configuration |
| --- | --- |
| baseline | Swin-B with Mixup, 50 epochs by default. Saves the selected checkpoint under runs_swin_replication/mixup/. |
| stage3 | Five-epoch continuation with a Stage 3 classifier head and frozen backbone. |
| overlap | Trains the matched control and overlapping patch embedding variant by default. |
| attention | Trains the matched control and learned attention pooling variant by default. |

Run the baseline first or point to an existing prepared root containing its run artifacts. Each follow-up uses the baseline checkpoint. Substitute the experiment name in the train and eval commands above. The paired experiments evaluate their saved variants together. Pass `--help` after the experiment name for its options. Baseline and Stage 3 evaluation also accept `--diffuse`.

The baseline code selects its checkpoint using a held-out subset of clear training videos. Natural-occlusion evaluation removes category/video pairs found in the clear training list. A video can still appear under different categories across the split.

## Oxford-IIIT Pet

Run from the repository root. The loader downloads the dataset on first use. Train the baseline first, then each continuation, then evaluate the five checkpoints together:

```sh
python experiment.py pet train baseline
python experiment.py pet train control
python experiment.py pet train attention
python experiment.py pet train overlap
python experiment.py pet train stage3
python experiment.py pet eval all
```

The Pet experiment uses approximately 10% of each class in the official trainval split for validation. Evaluation uses the official test split and scores each checkpoint on ordinary images and 15 diffuse occlusion conditions. Coverage ranges over 25%, 50%, and 75%, with block sizes of 1, 2, 4, 8, and 16 pixels. Results are written to `pet_runs/comparison.csv` and `pet_runs/diffuse_means.json`. Use `--data` and `--out` consistently across commands to change dataset and run locations.

## Code organization

`experiment.py` selects the appropriate script and forwards additional options. Each IRUO experiment has one module supporting both train and eval. The implementations live in `iruo/` and `pet/`. They can also be invoked directly. Dataset files, trained weights, and measured results are external to this repository.

## Datasets

The datasets used in this project are not included in this repository because of their size. They can be downloaded from the following sources:

| Dataset | Source |
|---|---|
| **IRUO / OVIS** | [Google Drive – OVIS Dataset](https://drive.google.com/drive/folders/1eE4lLKCbv54E866XBVce_ebh3oXYq99b) |
| **Oxford-IIIT Pet** | [University of Oxford – Pet Dataset](https://www.robots.ox.ac.uk/~vgg/data/pets/) |

The project source code and experiment results are available in this repository:

[Occlusion-research-paper – GitHub](https://github.com/JohnU93/Occlusion-research-paper)

**Note:** Dataset files must be downloaded separately before running the experiments. Refer to the individual experiment scripts for the expected dataset directory structure.
