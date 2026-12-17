"""Stand-alone zero-day baselines under the same protocol as MambaHybrid.

Detectors: Isolation Forest (paper setting and a validation-tuned setting), kNN distance to
benign training samples, an MLP autoencoder trained on benign traffic, and classifier-derived
scores of XGBoost (1-P(benign), max-softmax-probability, entropy). Hyperparameters are
selected only on the validation split with *known* attack classes (never held-out classes).

Every fitted model is stored under baseline_models/<config>/ and the per-flow validation and test
scores it produced under scores/baselines/<config>/, so that each reported value can be recomputed.

Usage: python baselines_zeroday.py <config_name> [<config_name> ...]
"""
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import torch
import yaml
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).parent))
import zd_common as Z  # noqa: E402

REV = Path(__file__).parent
OUT = REV / 'baselines'
OUT.mkdir(exist_ok=True)
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
SEEDS = [42, 1, 2, 3, 4]
MODELS = REV / 'baseline_models'
SCORES = REV / 'scores' / 'baselines'


def save_scores(config_name, method, seed, sv, st):
    d = SCORES / config_name
    d.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(d / f'{method}_seed{seed}.npz', val=np.asarray(sv, np.float32), test=np.asarray(st, np.float32))


def val_auroc(scores_val, yva, benign, known_attack_mask):
    m = (yva == benign) | known_attack_mask
    return roc_auc_score((yva[m] != benign).astype(int), scores_val[m])


def iforest(Xb, seed, n_est, max_samples, max_features):
    return IsolationForest(n_estimators=n_est, max_samples=max_samples, max_features=max_features,
                           contamination='auto', random_state=seed, n_jobs=8).fit(Xb)


def knn_scores(ref, X, k_list=(1, 5, 20), bs=4096):
    out = {k: [] for k in k_list}
    kmax = max(k_list)
    for i in range(0, len(X), bs):
        q = torch.tensor(X[i:i + bs], dtype=torch.float32, device=DEV)
        d = torch.cdist(q, ref)
        top = d.topk(kmax, dim=1, largest=False).values
        for k in k_list:
            out[k].append(top[:, :k].mean(1).cpu().numpy())
    return {k: np.concatenate(v) for k, v in out.items()}


def train_mlp_ae(Xb, Xva_b, seed, epochs=40, patience=5, bs=512):
    torch.manual_seed(seed)
    n_f = Xb.shape[1]
    net = torch.nn.Sequential(
        torch.nn.Linear(n_f, 256), torch.nn.ReLU(), torch.nn.Linear(256, 128), torch.nn.ReLU(),
        torch.nn.Linear(128, 64), torch.nn.ReLU(), torch.nn.Linear(64, 128), torch.nn.ReLU(),
        torch.nn.Linear(128, 256), torch.nn.ReLU(), torch.nn.Linear(256, n_f)).to(DEV)
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    X = torch.tensor(Xb, dtype=torch.float32, device=DEV)
    Xv = torch.tensor(Xva_b, dtype=torch.float32, device=DEV)
    best, bad, best_state = 1e9, 0, None
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(X), device=DEV)
        for i in range(0, len(X), bs):
            x = X[perm[i:i + bs]]
            loss = torch.nn.functional.mse_loss(net(x + 0.05 * torch.randn_like(x)), x)
            opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            v = float(torch.nn.functional.mse_loss(net(Xv), Xv))
        if v < best:
            best, bad = v, 0
            best_state = {k: t.clone() for k, t in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(best_state)
    net.eval()
    return net, ep + 1


@torch.no_grad()
def mlp_scores(net, X, bs=8192):
    out = []
    for i in range(0, len(X), bs):
        x = torch.tensor(X[i:i + bs], dtype=torch.float32, device=DEV)
        out.append(((net(x) - x) ** 2).mean(1).cpu().numpy())
    return np.concatenate(out)


def run(config_name):
    cfg = yaml.safe_load(open(REV / 'configs' / f'{config_name}.yaml', encoding='utf-8'))
    dataset = cfg['dataset']['name']
    holdout = cfg['hybrid']['zeroday_holdout_classes']
    classes = Z.load_classes(dataset)
    benign = classes.index(Z.DATASETS[dataset]['benign'])
    hidx = [classes.index(c) for c in holdout]
    Xtr, ytr = Z.load_split(dataset, 'train')
    Xva, yva = Z.load_split(dataset, 'val')
    Xte, yte = Z.load_split(dataset, 'test')
    keep = ~np.isin(ytr, hidx)
    Xtr_k, ytr_k = Xtr[keep], ytr[keep]
    Xb = Xtr_k[ytr_k == benign]
    Xva_b = Xva[yva == benign]
    known_attack_va = (~np.isin(yva, hidx)) & (yva != benign)
    res = dict(config=config_name, dataset=dataset, holdout=holdout, seeds=SEEDS,
               n_benign_train=int(len(Xb)), methods={})
    print(f'[{config_name}] benign train {len(Xb)}', flush=True)
    mdir = MODELS / config_name
    mdir.mkdir(parents=True, exist_ok=True)

    # ---------- Isolation Forest: paper setting ----------
    t0 = time.time()
    r = {}
    for s in SEEDS:
        m = iforest(Xb, s, 200, 'auto', 1.0)
        sv, st = -m.score_samples(Xva), -m.score_samples(Xte)
        joblib.dump(m, mdir / f'iforest_paper_seed{s}.joblib', compress=3)
        save_scores(config_name, 'isolation_forest_paper', s, sv, st)
        r[s] = Z.evaluate_scores(dataset, holdout, sv, st, yva, yte, classes)
    res['methods']['isolation_forest_paper'] = dict(params=dict(n_estimators=200, max_samples='auto',
                                                                max_features=1.0), per_seed=r)
    print(f'  IF paper done {time.time()-t0:.0f}s', flush=True)

    # ---------- Isolation Forest: validation-tuned ----------
    grid, best = [], None
    for n_est in (100, 200, 400):
        for ms in (256, 1024, 4096):
            for mf in (1.0, 0.5):
                m = iforest(Xb, 42, n_est, ms, mf)
                a = val_auroc(-m.score_samples(Xva), yva, benign, known_attack_va)
                grid.append(dict(n_estimators=n_est, max_samples=ms, max_features=mf, val_auroc=float(a)))
                if best is None or a > best[0]:
                    best = (a, n_est, ms, mf)
    r = {}
    for s in SEEDS:
        m = iforest(Xb, s, best[1], best[2], best[3])
        sv, st = -m.score_samples(Xva), -m.score_samples(Xte)
        joblib.dump(m, mdir / f'iforest_tuned_seed{s}.joblib', compress=3)
        save_scores(config_name, 'isolation_forest_tuned', s, sv, st)
        r[s] = Z.evaluate_scores(dataset, holdout, sv, st, yva, yte, classes)
    res['methods']['isolation_forest_tuned'] = dict(
        params=dict(n_estimators=best[1], max_samples=best[2], max_features=best[3]),
        val_grid=grid, per_seed=r)
    print(f'  IF tuned done {time.time()-t0:.0f}s best={best}', flush=True)

    # ---------- kNN distance to benign training samples ----------
    r, ksel = {}, None
    for s in SEEDS:
        rng = np.random.RandomState(s)
        idx = rng.choice(len(Xb), min(100000, len(Xb)), replace=False)
        np.savez_compressed(mdir / f'knn_reference_seed{s}.npz', benign_train_index=idx)
        ref = torch.tensor(Xb[idx], dtype=torch.float32, device=DEV)
        sv, st = knn_scores(ref, Xva), knn_scores(ref, Xte)
        if ksel is None:
            aucs = {k: val_auroc(sv[k], yva, benign, known_attack_va) for k in sv}
            ksel = max(aucs, key=aucs.get)
            res['methods_knn_val_auroc_by_k'] = {str(k): float(v) for k, v in aucs.items()}
        save_scores(config_name, 'knn_distance', s, sv[ksel], st[ksel])
        r[s] = Z.evaluate_scores(dataset, holdout, sv[ksel], st[ksel], yva, yte, classes)
    res['methods']['knn_distance'] = dict(params=dict(k=ksel, reference_samples=100000), per_seed=r)
    print(f'  kNN done {time.time()-t0:.0f}s k={ksel}', flush=True)

    # ---------- MLP autoencoder ----------
    r, eps = {}, {}
    for s in SEEDS:
        net, ne = train_mlp_ae(Xb, Xva_b, s)
        sv, st = mlp_scores(net, Xva), mlp_scores(net, Xte)
        torch.save(net.state_dict(), mdir / f'mlp_autoencoder_seed{s}.pt')
        save_scores(config_name, 'mlp_autoencoder', s, sv, st)
        r[s] = Z.evaluate_scores(dataset, holdout, sv, st, yva, yte, classes)
        eps[s] = ne
        print(f'    MLP-AE seed {s}: {ne} epochs', flush=True)
    res['methods']['mlp_autoencoder'] = dict(
        params=dict(layers='F-256-128-64-128-256-F', noise=0.05, lr=1e-3, batch=512, patience=5,
                    epochs_run=eps), per_seed=r)
    print(f'  MLP-AE done {time.time()-t0:.0f}s', flush=True)

    # ---------- XGBoost classifier: known-class metrics + classifier-derived scores ----------
    from xgboost import XGBClassifier
    kept = sorted(set(range(len(classes))) - set(hidx))
    remap = {o: n for n, o in enumerate(kept)}
    ytr_m = np.array([remap[v] for v in ytr_k])
    xgb = XGBClassifier(n_estimators=200, max_depth=8, learning_rate=0.1, tree_method='hist',
                        device='cuda', random_state=42, n_jobs=8, eval_metric='mlogloss')
    ts = time.time()
    xgb.fit(Xtr_k, ytr_m)
    res['xgb_train_seconds'] = time.time() - ts
    pv, pt = xgb.predict_proba(Xva), xgb.predict_proba(Xte)
    xgb.save_model(mdir / 'xgboost.json')
    save_scores(config_name, 'xgboost_proba', 42, pv, pt)
    km = ~np.isin(yte, hidx)
    res['xgboost_known_class_metrics'] = Z.known_class_metrics(
        np.array([remap[v] for v in yte[km]]), pt[km].argmax(1))
    bn = remap[benign]
    ent = lambda p: -(p * np.log(np.clip(p, 1e-12, 1))).sum(1)
    res['methods']['xgboost_p_attack'] = dict(per_seed={42: Z.evaluate_scores(
        dataset, holdout, 1 - pv[:, bn], 1 - pt[:, bn], yva, yte, classes)})
    res['methods']['xgboost_msp'] = dict(per_seed={42: Z.evaluate_scores(
        dataset, holdout, 1 - pv.max(1), 1 - pt.max(1), yva, yte, classes)})
    res['methods']['xgboost_entropy'] = dict(per_seed={42: Z.evaluate_scores(
        dataset, holdout, ent(pv), ent(pt), yva, yte, classes)})
    print(f'  XGBoost done {time.time()-t0:.0f}s', flush=True)

    json.dump(res, open(OUT / f'{config_name}.json', 'w'), indent=1)
    print(f'[{config_name}] saved ({time.time()-t0:.0f}s)', flush=True)


if __name__ == '__main__':
    for name in sys.argv[1:]:
        run(name)
