<div align="center">

# RegExplainer

**[RegExplainer: Generating Explanations for Graph Neural Networks in Regression Tasks](https://proceedings.neurips.cc/paper_files/paper/2024/hash/909f526db5127f8bd8158af32d9e313a-Abstract-Conference.html)**

Jiaxing Zhang · Zhuomin Chen · Hao Mei · Longchao Da · Dongsheng Luo · Hua Wei

<a href="https://proceedings.neurips.cc/paper_files/paper/2024/hash/909f526db5127f8bd8158af32d9e313a-Abstract-Conference.html"><img alt="NeurIPS 2024" src="https://img.shields.io/badge/NeurIPS%202024-24466D"></a>
<a href="#installation"><img alt="Python 3.12" src="https://img.shields.io/badge/Python-3.12-3776AB"></a>
<a href="#installation"><img alt="PyTorch 2.5.1" src="https://img.shields.io/badge/PyTorch-2.5.1-EE4C2C"></a>

<a href="https://proceedings.neurips.cc/paper_files/paper/2024/hash/909f526db5127f8bd8158af32d9e313a-Abstract-Conference.html">Paper</a> · <a href="https://tabzhangjx.github.io/RegExplainer/">Project page</a> · <a href="https://drive.google.com/file/d/1c6fdyN__6qK3opYYDiAcTBr1TQt1AMSB/view?usp=sharing">Dataset</a> · <a href="#quick-start">Quick start</a> · <a href="#experiments">Experiments</a> · <a href="#citation">Citation</a>

</div>

Which edges explain a continuous prediction? RegExplainer compares graph representations and learns edge masks through a contrastive objective. The training code separates graph-pair construction from mask prediction so each can be studied independently.

## Interactive project page

[Explore the method](https://tabzhangjx.github.io/RegExplainer/#idea) · [Compare published results](https://tabzhangjx.github.io/RegExplainer/#results) · [Build a command](https://tabzhangjx.github.io/RegExplainer/#code) · [Download the comparison CSV](https://tabzhangjx.github.io/RegExplainer/results.csv)

The [CPU check](https://tabzhangjx.github.io/RegExplainer/cpu-check.csv) pairs seeds 7, 17 and 27 for one explainer epoch. It tests the code path independently of the published benchmark. After installing the dependencies, run the [check script](examples/project_check.py) from the repository root.

```bash
python examples/project_check.py
```

The command generates 30 small graphs in a temporary directory. It requires no external data.

The static site lives on the [gh-pages branch](https://github.com/tabzhangjx/RegExplainer/tree/gh-pages).

## Installation

Run commands from the repository root. The CPU environment was tested with Python 3.12, PyTorch 2.5.1 and PyTorch Geometric 2.6.1.

```bash
python -m venv .venv
```

Activate with `.\.venv\Scripts\Activate.ps1` in Windows PowerShell or `source .venv/bin/activate` in Bash. Then install the pinned dependencies.

```bash
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

Preview the resolved settings with `python run.py explain --dry-run`. Use `python run.py train --help` or `python run.py explain --help` for all options.

## Quick start

For a self-contained example, run the [tests](#tests) on generated graphs. With the [released data](#data) in place, check the full training and explanation path in two short runs.

```bash
python run.py train --dataset bareg1 --epochs 1 --seed 42
python run.py explain --dataset bareg1 --explainer CTLMIXSFTPGE --epochs 1 --seeds 7
```

## Data

Download the [RegExplainer data archive](https://drive.google.com/file/d/1c6fdyN__6qK3opYYDiAcTBr1TQt1AMSB/view?usp=sharing) and unpack the required files under `data/dataset/`.

| Dataset key | Expected files |
| --- | --- |
| `bareg1`, `bareg2` | `bareg1.pkl`, `bareg2.pkl` |
| `triangles`, `triangles_small` | `triangles.pkl`, `triangles_small.pkl` |
| `crippen` | `crippen_train.pkl` and `crippen_test.pkl` |

The BA regression and triangle pickles contain adjacency matrices, features, regression targets and explanation annotations. See the [dataset loader](utils/dataset_util/dataset_loaders.py) for dataset-specific annotation formats. The regression objective divides by absolute target values. Check for zero targets before using custom data.

The default root is `data/`. To keep runs separate, set `XAIG_DATA_DIR` to another root containing a `dataset/` subdirectory. Relative paths resolve from the repository root. Only load pickle files and checkpoints you trust.

## Experiments

Train GraphGCN once, then compare the mixed and unmixed contrastive models on the same checkpoint.

```bash
python run.py train --dataset bareg1 --seed 42
python run.py explain --dataset bareg1 --explainer CTLMIXSFTPGE --seeds 0 1 2
python run.py explain --dataset bareg1 --explainer CTLPGE --seeds 0 1 2
```

| `--explainer` | Method | Default epochs |
| --- | --- | --- |
| `CTLMIXSFTPGE` | RegExplainer with graph mixing and contrastive loss | 30 |
| `CTLPGE` | Contrastive PGExplainer | 30 |
| `PGE` | PGExplainer | 100 |
| `GNNE` | GNNExplainer | 30 |

The predictor trains for up to 3,000 epochs and selects the lowest validation MAPE. The explainer defaults to seeds 0–9. Pass `--epochs` separately to each stage. Graph pairs use the original transposed edge order and assign cross-graph edges to the donor mask.

## Results and checkpoints

The trainer selects a checkpoint at `data/checkpoints/GraphGCN/bareg1/best_model`. Explanation runs write `config.json` and `scores.json` under `data/results/scores/<explainer>/<dataset>/GraphGCN/<run-id>/`. Each score row is `[seed, AUC, RDD]`. RDD is one minus the root mean squared error of the edge scores.

The run ID depends on explainer settings and seeds. Changing the predictor or dataset contents in place does not change the ID. Repeating a run can replace its files. Use separate data roots to preserve comparisons.

Per-graph explanations appear under `data/results/visualization/`. Predictor RMSE and MAPE are aggregated by target count across batches. AUC measures edge ranking, while MAPE measures prediction error.

## Code map

The [legacy sweeps](experiments/legacy_sweeps.py) preserve earlier exploratory scripts. Some refer to unreleased variants. Use the documented CLI for the supported paths.

| Module | Role |
| --- | --- |
| [`experiments/runner.py`](experiments/runner.py) | Training and explanation orchestration |
| [`explainers/CTLMIXSFTPGExplainer.py`](explainers/CTLMIXSFTPGExplainer.py) | Contrastive mask learning |
| [`explainers/mixing.py`](explainers/mixing.py) | Paired graphs and edge ownership |
| [`utils/training.py`](utils/training.py) | Predictor optimization |
| [`utils/explaining.py`](utils/explaining.py) | Evaluation and saved explanations |

## Tests

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

Tests generate 30 graphs with different edge counts, train a small predictor, reload its checkpoint and evaluate all four methods. Separate tests check the order and ownership of mixed edges. Published benchmark data are not needed. These checks cover execution and numerical consistency. For benchmark results and the full protocol, see the [paper](https://proceedings.neurips.cc/paper_files/paper/2024/hash/909f526db5127f8bd8158af32d9e313a-Abstract-Conference.html).

## Citation

If you use this work, please cite the paper.

```bibtex
@inproceedings{zhang2024regexplainer,
  title = {{RegExplainer: Generating Explanations for Graph Neural Networks in Regression Tasks}},
  author = {Jiaxing Zhang and Zhuomin Chen and Hao Mei and Longchao Da and Dongsheng Luo and Hua Wei},
  year = {2024},
  booktitle = {Advances in Neural Information Processing Systems},
  volume = {37},
  pages = {79282--79306},
  doi = {10.52202/079017-2517},
  url = {https://proceedings.neurips.cc/paper_files/paper/2024/hash/909f526db5127f8bd8158af32d9e313a-Abstract-Conference.html}
}
```
