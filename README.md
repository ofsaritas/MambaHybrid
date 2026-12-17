# MambaHybrid

Code and trained weights for:

**MambaHybrid: a joint Mamba classifier and autoencoder for detecting zero-day network attacks that deviate strongly from benign traffic**  
Ömer Faruk Sarıtaş, Abdullah Avan  
https://github.com/ofsaritas/MambaHybrid

## Contents

- `multi/`: model, train, evaluate, configs
- `src/`: Mamba blocks, preprocessing, metrics
- `scripts/`: baselines and analysis utilities
- `weights/`: trained checkpoints (CICIDS2017, UNSW-NB15)
- `results/`: metrics of the original submission (JSON)
- `revision/`: pipeline, results and configs of the revised paper (see below)
- `weights/revision/`: model-only checkpoints of every revision run (about 3 MB each)

Raw datasets are not included. Download CICIDS2017 and UNSW-NB15 from their official sources.

## Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

From the repository root:

```bash
# Windows PowerShell
$env:PYTHONPATH = (Get-Location).Path

# Linux/macOS
export PYTHONPATH=$PWD
```

The selective scan is a custom autograd implementation with a fused Triton kernel (`triton` on Linux, `triton-windows` on Windows). It was checked against the official `mamba-ssm` 2.3.2.post1 block (`scripts/verify_equivalence.py`, `results/equivalence_check.json`), so `mamba-ssm` itself is not required.

## Datasets

| Dataset | Link |
|---------|------|
| CICIDS2017 | https://www.unb.ca/cic/datasets/ids-2017.html |
| UNSW-NB15 | https://research.unsw.edu.au/projects/unsw-nb15-dataset |

Place raw CSVs under the paths in the YAML configs (`data/raw/...`), or edit those paths.

## Train

```bash
python multi/train_hybrid.py --config multi/configs/hybrid_cicids2017_smote.yaml --seed 42
python multi/train_hybrid.py --config multi/configs/hybrid_cicids2017_smote_v2.yaml --seed 42
python multi/train_hybrid.py --config multi/configs/hybrid_unsw_nb15.yaml --seed 42
```

UNSW standalone trainer (same protocol, pure-PyTorch path):

```bash
python scripts/unsw_nb15_mamba_hybrid_zeroday.py
```

## Evaluate / load weights

```bash
python multi/evaluate_hybrid.py \
  --config multi/configs/hybrid_cicids2017_smote_v2.yaml \
  --run_dir weights/CICIDS2017/mamba_hybrid_v2/seed_42

python scripts/load_weights_demo.py
```

Released checkpoints:

| Path | Holdout |
|------|---------|
| `weights/CICIDS2017/mamba_hybrid/seed_42/checkpoints/best.pt` | Bot, PortScan |
| `weights/CICIDS2017/mamba_hybrid_v2/seed_42/checkpoints/best.pt` | DDoS, DoS Hulk |
| `weights/UNSW-NB15/mamba_hybrid_zeroday_best.pt` | Worms, Shellcode |

## Baselines

```bash
python scripts/classical_baseline.py
python scripts/decoupled_zeroday_baseline_multiseed.py
python scripts/hybrid_operating_point_analysis.py
```

Reported metrics are also under `results/`.

## Revision pipeline

The revised paper (response to the IJISS reviewers) repeats every experiment with several seeds, a Mamba autoencoder
trained without the classifier, a dense autoencoder, tuned classical detectors and two evaluation protocols.
All code is in `revision/`. Paths are relative or taken from environment variables
(`MH_DATA_ROOT` for the preprocessed arrays, `MH_LEGACY_DIR` for the checkpoints of the original submission).

| Step | Script |
|------|--------|
| Correct the UNSW-NB15 arrays (z-score of the three categorical columns) | `revision/make_unsw_catscaled.py` |
| Write the YAML configs of all runs | `revision/gen_configs.py` |
| Train all runs sequentially (skips finished runs) | `revision/run_queue.py` |
| Evaluate protocols A and B, FPR sweeps, head combination | `revision/revision_eval.py --all` |
| Baselines (Isolation Forest, kNN, MLP autoencoder, XGBoost) | `revision/baselines_zeroday.py` |
| Model-independent class deviation | `revision/deviation_analysis.py` |
| Check of the original checkpoints | `revision/legacy_check.py` |
| All-flows check of the withheld UNSW-NB15 classes | `revision/all_flows_check.py` |
| Tables and the `\V{key}` macros of the paper | `revision/make_tables.py` |

```bash
export MH_DATA_ROOT=/path/to/preprocessed_arrays
python revision/make_unsw_catscaled.py
python revision/gen_configs.py
python revision/run_queue.py
python revision/revision_eval.py --all
python revision/baselines_zeroday.py
python revision/deviation_analysis.py
```

Results of every run are in `revision/results/runs/<dataset>/<run>/seed_<n>/` and the model-only checkpoint of the
selected epoch is in `weights/revision/<dataset>/<run>/seed_<n>/best_model.pt`.
Runs: `joint` (MambaHybrid), `ae_only` (Mamba autoencoder control), `v1_joint`, `v2_joint`, `v3_joint`
(family-level DoS holdout), `order_*` (feature-order sensitivity), `*_cw` (class weights).

Corrections to the original submission (disclosed in the paper and its supplement):
the CICIDS2017 training script always applied balanced class weights although the text said they were
disabled (the UNSW-NB15 script did not), the three categorical
UNSW-NB15 fields were not standardised, the best checkpoint could be chosen during the classifier warm-up,
and SMOTE was used for CICIDS2017 only. The revision trains without class weights, with standardised categorical
fields, and selects the checkpoint after the warm-up.

Known limitation: the clipping limits, imputation values and scaling statistics are fitted on the whole training
partition, before the held-out classes are removed. Their labels are not used, and the effect was not measured.

## Citation

```bibtex
@article{saritas2026mambahybrid,
  title   = {{MambaHybrid}: a joint Mamba classifier and autoencoder for detecting zero-day network attacks that deviate strongly from benign traffic},
  author  = {Sar{\i}ta{\c{s}}, {\"O}mer Faruk and Avan, Abdullah},
  journal = {International Journal of Information Security Science},
  year    = {2026},
  note    = {Under review}
}
```

## License

MIT: see [LICENSE](LICENSE).

Contact: omer@kayseri.edu.tr
