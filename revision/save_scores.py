"""Store the per-flow validation and test outputs of every trained MambaHybrid run.

For each finished run the best checkpoint (and, where the sensitivity table needs it, the last one)
is loaded and applied to the validation and test flows. The class logits and the reconstruction
error of every flow are written to scores/mamba/<dataset>/<run>/seed_<n>_<checkpoint>.npz, so that
every reported AUROC, rate and macro F1 can be recomputed without the model.
"""
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).parent))
import revision_eval as E  # noqa: E402
import zd_common as Z  # noqa: E402

REV = Path(__file__).parent
LAST_NEEDED = {('UNSW-NB15', 'joint'), ('CICIDS2017', 'v2_joint')}


def main():
    data = {}
    for seed_dir in sorted((REV / 'runs').glob('*/*/seed_*')):
        dataset, run = seed_dir.parent.parent.name, seed_dir.parent.name
        if not (seed_dir / 'eval.json').exists():
            continue
        if dataset not in data:
            data[dataset] = (Z.load_split(dataset, 'val')[0], Z.load_split(dataset, 'test')[0])
        for ckpt in ('best', 'last') if (dataset, run) in LAST_NEEDED else ('best',):
            out = REV / 'scores' / 'mamba' / dataset / run / f'{seed_dir.name}_{ckpt}.npz'
            if out.exists():
                continue
            ck = torch.load(seed_dir / 'checkpoints' / f'{ckpt}.pt', map_location=E.DEV, weights_only=False)
            cfg = yaml.safe_load(open(seed_dir / 'config_snapshot.yaml', encoding='utf-8'))
            perm = np.array(ck.get('feature_perm', list(range(ck['n_features']))))
            model = E.build_model(ck, cfg)
            Xva, Xte = data[dataset]
            lg_va, err_va = E.forward_all(model, Xva[:, perm])
            lg_te, err_te = E.forward_all(model, Xte[:, perm])
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = out.with_suffix('.tmp.npz')
            np.savez_compressed(tmp, logits_val=lg_va.astype(np.float32), err_val=err_va.astype(np.float32),
                                logits_test=lg_te.astype(np.float32), err_test=err_te.astype(np.float32),
                                holdout_indices=np.array(ck['holdout_indices']), feature_perm=perm,
                                epoch=ck['epoch'])
            tmp.replace(out)
            print('saved', out.relative_to(REV), flush=True)


if __name__ == '__main__':
    main()
