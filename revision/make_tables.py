"""Generate LaTeX tables and number macros for the revised manuscript directly from the JSON results.

Every number that appears in the manuscript tables or text macros is produced here from
experiment outputs; nothing is typed by hand.
"""
import json
from pathlib import Path

import numpy as np
from scipy import stats

import collect as C

EXP = Path(__file__).parent
OUT = EXP.parent / 'manuscript' / 'generated'
OUT.mkdir(parents=True, exist_ok=True)
R = C.collect()
MACROS = {}


def f3(x):
    return f'{x:.3f}'


def cell(m, s, n, bold=False, prec=3):
    txt = f'{m:.{prec}f}' + (f'$\\pm${s:.{prec}f}' if n > 1 else '')
    return f'\\textbf{{{txt}}}' if bold else txt


def welch(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a.mean() - b.mean()
    if len(a) < 2 or len(b) < 2:
        return d, None
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = np.sqrt(va + vb)
    if se == 0:
        return d, (d, d)
    dfree = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    t = stats.t.ppf(0.975, dfree)
    return d, (d - t * se, d + t * se)


# ---------------------------------------------------------------- value access
def mh_vals(k, score, cls, key):
    ev = R[k]['joint']
    return [e['zeroday'][score][cls][key]['auroc'] for e in ev.values()]


def ae_vals(k, cls, key):
    ev = R[k]['ae_only']
    return [e['zeroday']['reconstruction'][cls][key]['auroc'] for e in ev.values()]


def base_vals(k, method, cls, key):
    b = R[k]['baselines']
    if not b or method not in b['methods']:
        return []
    return [v[cls][key]['auroc'] for v in b['methods'][method]['per_seed'].values()]


METHODS = [
    ('MambaHybrid, reconstruction', lambda k, c, key: mh_vals(k, 'reconstruction', c, key)),
    ('Mamba autoencoder only (no classifier)', lambda k, c, key: ae_vals(k, c, key)),
    ('MambaHybrid, max softmax prob.', lambda k, c, key: mh_vals(k, 'msp', c, key)),
    ('MambaHybrid, energy', lambda k, c, key: mh_vals(k, 'energy', c, key)),
    ('MambaHybrid, $1-P(\\mathrm{benign})$', lambda k, c, key: mh_vals(k, 'p_attack', c, key)),
    ('XGBoost, $1-P(\\mathrm{benign})$', lambda k, c, key: base_vals(k, 'xgboost_p_attack', c, key)),
    ('XGBoost, max softmax prob.', lambda k, c, key: base_vals(k, 'xgboost_msp', c, key)),
    ('XGBoost, entropy', lambda k, c, key: base_vals(k, 'xgboost_entropy', c, key)),
    ('Isolation Forest, paper setting', lambda k, c, key: base_vals(k, 'isolation_forest_paper', c, key)),
    ('Isolation Forest, tuned', lambda k, c, key: base_vals(k, 'isolation_forest_tuned', c, key)),
    ('kNN distance to benign', lambda k, c, key: base_vals(k, 'knn_distance', c, key)),
    ('MLP autoencoder', lambda k, c, key: base_vals(k, 'mlp_autoencoder', c, key)),
]
SHORT = {'Bot': 'Bot', 'PortScan': 'PortScan', 'DDoS': 'DDoS', 'DoS Hulk': 'DoS Hulk',
         'Worms': 'Worms', 'Shellcode': 'Shellcode', 'DoS GoldenEye': 'GoldenEye',
         'DoS slowloris': 'slowloris', 'DoS Slowhttptest': 'Slowhttptest'}
CFG_LABEL = {'v1': 'CICIDS2017 v1', 'v2': 'CICIDS2017 v2', 'v3': 'CICIDS2017 v3',
             'unsw': 'UNSW-NB15'}


def auroc_table(name, cfgs, key, caption, label):
    cols = [(k, c) for k in cfgs for c in R[k]['cfg']['holdout'] if R[k]['joint']]
    table = {m: [] for m, _ in METHODS}
    for k, c in cols:
        stats_ = []
        for m, fn in METHODS:
            v = fn(k, c, key)
            stats_.append(C.ms(v) if len(v) else None)
        best = max((s[0] for s in stats_ if s), default=None)
        for (m, _), s in zip(METHODS, stats_):
            table[m].append(None if s is None else cell(*s, bold=(round(s[0], 3) == round(best, 3))))
    head1 = ' & '.join(f'\\multicolumn{{{len(R[k]["cfg"]["holdout"])}}}{{c}}{{{CFG_LABEL[k]}}}'
                       for k in cfgs if R[k]['joint'])
    head2 = ' & '.join(SHORT[c] for k, c in cols)
    lines = ['\\begin{table*}[htbp]', '\\centering', '\\scriptsize',
             f'\\caption{{{caption}}}', f'\\label{{{label}}}',
             '\\begin{tabular}{l' + 'c' * len(cols) + '}', '\\toprule',
             f'Detector & {head1} \\\\', f' & {head2} \\\\', '\\midrule']
    for m, _ in METHODS:
        row = [x if x is not None else '--' for x in table[m]]
        lines.append(f'{m} & ' + ' & '.join(row) + ' \\\\')
    lines += ['\\bottomrule', '\\end{tabular}', '\\end{table*}']
    (OUT / f'{name}.tex').write_text('\n'.join(lines), encoding='utf-8')
    return cols


def known_table():
    rows = []
    for k in ('v1', 'v2', 'v3', 'unsw'):
        ev = R[k]['joint']
        if not ev:
            continue
        mh = [e['known_class_metrics'] for e in ev.values()]
        lab = CFG_LABEL[k]
        nk = list(ev.values())[0]['n_known_classes']
        cells = []
        for m in ('accuracy', 'weighted_f1', 'macro_f1', 'mcc'):
            cells.append(cell(*C.ms([x[m] for x in mh]), prec=3))
        rows.append(f'{lab} ({nk} known classes) & MambaHybrid ($n={len(mh)}$) & ' + ' & '.join(cells) + ' \\\\')
        b = R[k]['baselines']
        if b and 'xgboost_known_class_metrics' in b:
            xm = b['xgboost_known_class_metrics']
            rows.append(' & XGBoost (deterministic) & ' + ' & '.join(f'{xm[m]:.3f}' for m in
                         ('accuracy', 'weighted_f1', 'macro_f1', 'mcc')) + ' \\\\')
        rows.append('\\midrule')
    if rows:
        rows = rows[:-1]
    lines = ['\\begin{table}[htbp]', '\\centering', '\\scriptsize',
             '\\caption{Known-class classification on the test split, '
             'mean$\\pm$std over seeds.}', '\\label{tab:known}',
             '\\begin{tabular}{llcccc}', '\\toprule',
             'Configuration & Model & Acc. $\\uparrow$ & Weighted F1 $\\uparrow$ & Macro F1 $\\uparrow$ & MCC $\\uparrow$ \\\\', '\\midrule'] + rows + \
            ['\\bottomrule', '\\end{tabular}', '\\end{table}']
    (OUT / 'tab_known.tex').write_text('\n'.join(lines), encoding='utf-8')


# ====================================================================== macros
MKEY = {'MambaHybrid, reconstruction': 'mhrec', 'Mamba autoencoder only (no classifier)': 'aeonly',
        'MambaHybrid, max softmax prob.': 'mhmsp', 'MambaHybrid, energy': 'mhenergy',
        'MambaHybrid, $1-P(\\mathrm{benign})$': 'mhpatt', 'XGBoost, $1-P(\\mathrm{benign})$': 'xgbpatt',
        'XGBoost, max softmax prob.': 'xgbmsp', 'XGBoost, entropy': 'xgbent',
        'Isolation Forest, paper setting': 'ifpaper', 'Isolation Forest, tuned': 'iftuned',
        'kNN distance to benign': 'knn', 'MLP autoencoder': 'mlpae'}


def mac(key, text):
    MACROS[key] = text


def thousands(n):
    return f'{int(n):,}'.replace(',', '{,}')


def write_macros():
    lines = ['\\makeatletter',
             '\\newcommand{\\V}[1]{\\@ifundefined{V@#1}{\\textbf{??#1??}}{\\csname V@#1\\endcsname}}']
    for k, v in sorted(MACROS.items()):
        lines.append(f'\\expandafter\\gdef\\csname V@{k}\\endcsname{{{v}}}')
    lines.append('\\makeatother')
    (OUT / 'values.tex').write_text('\n'.join(lines), encoding='utf-8')


def dataset_macros():
    import numpy as np
    import zd_common as Z
    for ds, tag in (('CICIDS2017', 'cic'), ('UNSW-NB15', 'unsw')):
        p = Path(Z.DATASETS[ds]['dir'])
        p = p if p.is_absolute() else Z.DATA_ROOT / p
        d = json.load(open(p / 'done.json'))
        ytr, yva, yte = (np.load(p / f'y_{s}.npy') for s in ('train', 'val', 'test'))
        classes = Z.load_classes(ds)
        clean = d['rows_after_clean']
        mac(f'{tag}-raw', thousands(clean + d['duplicates_removed']))
        mac(f'{tag}-dup', thousands(d['duplicates_removed']))
        mac(f'{tag}-clean', thousands(clean))
        mac(f'{tag}-feat', str(d['n_features_transformed']))
        mac(f'{tag}-nclass', str(len(classes)))
        mac(f'{tag}-val', thousands(len(yva)))
        mac(f'{tag}-test', thousands(len(yte)))
        mac(f'{tag}-trainstored', thousands(len(ytr)))
        mac(f'{tag}-trainreal', thousands(clean - len(yva) - len(yte)))
        ov = json.load(open(Path(__file__).parent / 'analysis' / 'overlap_check.json'))[ds]['before_clipping']
        mac(f'{tag}-overlap-trval', thousands(ov['train_val']['distinct']))
        mac(f'{tag}-overlap-trte', thousands(ov['train_test']['distinct']))
        mac(f'{tag}-overlap-vate', thousands(ov['val_test']['distinct']))
        b = classes.index(Z.DATASETS[ds]['benign'])
        nb = int((ytr == b).sum() + (yva == b).sum() + (yte == b).sum())
        mac(f'{tag}-benignshare', f'{100 * nb / clean:.1f}')
        for ci, c in enumerate(classes):
            mac(f'nval-{c}', thousands((yva == ci).sum()))
            mac(f'ntest-{c}', thousands((yte == ci).sum()))
            mac(f'next-{c}', thousands((yva == ci).sum() + (yte == ci).sum()))
            mac(f'ntrain-{c}', thousands((ytr == ci).sum()))
            mac(f'ntot-{c}', thousands((ytr == ci).sum() + (yva == ci).sum() + (yte == ci).sum()))
            if c.endswith('Sql Injection'):
                mac('ntot-SqlInjection', MACROS[f'ntot-{c}'])


def value_macros():
    for k, e in R.items():
        if not e['joint']:
            continue
        mac(f'{k}-nseeds-mh', str(len(e['joint'])))
        mac(f'{k}-nseeds-ae', str(len(e['ae_only'])))
        for key, proto in (('extended', 'A'), ('extended_vs_known', 'B'), ('test_only', 'T')):
            for c in e['cfg']['holdout']:
                for m, fn in METHODS:
                    v = fn(k, c, key)
                    if len(v):
                        mm, ss, n = C.ms(v)
                        mac(f'{k}-{proto}-{MKEY[m]}-{c}', f'{mm:.3f}' + (f'$\\pm${ss:.3f}' if n > 1 else ''))
                        mac(f'{k}-{proto}-{MKEY[m]}-{c}-mean', f'{mm:.3f}')
        for c in e['cfg']['holdout']:
            for tag_, sc_ in (('energy', 'energy'), ('rec', 'reconstruction')):
                v = mh_vals(k, sc_, c, 'extended')
                mac(f'{k}-A-seedmin-{tag_}-{c}', f'{min(v):.2f}')
                mac(f'{k}-A-seedmax-{tag_}-{c}', f'{max(v):.2f}')
        for m_ in ('accuracy', 'weighted_f1', 'macro_f1', 'mcc'):
            v = [x['known_class_metrics'][m_] for x in e['joint'].values()]
            mm, ss, n = C.ms(v)
            mac(f'{k}-known-mh-{m_}', f'{mm:.3f}$\\pm${ss:.3f}' if n > 1 else f'{mm:.3f}')
            if e['baselines'] and 'xgboost_known_class_metrics' in e['baselines']:
                mac(f'{k}-known-xgb-{m_}', f"{e['baselines']['xgboost_known_class_metrics'][m_]:.3f}")


# ====================================================================== further tables
DEV = json.load(open(EXP / 'deviation' / 'class_deviation.json', encoding='utf-8')) \
    if (EXP / 'deviation' / 'class_deviation.json').exists() else {}


def heldout_table():
    rows = []
    for k in ('v1', 'v2', 'unsw'):
        e = R[k]
        if not e['joint']:
            continue
        ds = e['cfg']['ds']
        for c in e['cfg']['holdout']:
            dv = DEV.get(ds, {}).get(c, {})
            aucs = [x['zeroday']['reconstruction'][c]['extended'] for x in e['joint'].values()]
            hw = np.mean([(a['ci_high'] - a['ci_low']) / 2 for a in aucs])
            m, sd, n = C.ms([a['auroc'] for a in aucs])
            rows.append(f"{CFG_LABEL[k]} & {SHORT[c]} & \\V{{nval-{c}}} & \\V{{ntest-{c}}} & "
                        f"{dv.get('knn_auroc', float('nan')):.3f} & {dv.get('group', '--')} & "
                        f"{m:.3f}$\\pm${sd:.3f} & $\\pm${hw:.3f} \\\\")
    lines = ['\\begin{table}[htbp]', '\\centering', '\\scriptsize',
             '\\caption{Held-out classes: sample sizes, deviation from benign traffic, and reconstruction AUROC.}',
             '\\label{tab:heldout}', '\\begin{tabular}{llrrrlcc}', '\\toprule',
             'Config. & Class & Val & Test & kNN AUROC $\\uparrow$ & Deviation & MambaHybrid AUROC $\\uparrow$ & CI half-width $\\downarrow$ \\\\',
             '\\midrule'] + rows + ['\\bottomrule', '\\end{tabular}', '\\end{table}']
    (OUT / 'tab_heldout.tex').write_text('\n'.join(lines), encoding='utf-8')


FPRS = ['0.001', '0.005', '0.010', '0.020', '0.050', '0.100']


def sweep_vals(k, score, c, f, field='detection_rate'):
    out = []
    for e in R[k]['joint'].values():
        out.append(e['zeroday'][score][c]['sweep_extended'][f][field])
    return out


def fpr_table():
    rows = []
    for k in ('v1', 'v2', 'unsw'):
        e = R[k]
        if not e['joint']:
            continue
        for c in e['cfg']['holdout']:
            cells = []
            for f in FPRS:
                m, sd, n = C.ms(sweep_vals(k, 'reconstruction', c, f))
                cells.append(f'{100 * m:.1f}')
            cfg_short = {'v1': 'CIC v1', 'v2': 'CIC v2', 'unsw': 'UNSW'}[k]
            rows.append(f'{SHORT[c]} ({cfg_short}) & ' + ' & '.join(cells) + ' \\\\')
    lines = ['\\begin{table}[htbp]', '\\centering', '\\scriptsize',
             '\\caption{MambaHybrid detection rate at fixed benign false-positive rates.}', '\\label{tab:fpr}', '\\begin{tabular}{lcccccc}', '\\toprule',
             'Class (configuration) & 0.1\\% $\\uparrow$ & 0.5\\% $\\uparrow$ & 1\\% $\\uparrow$ & 2\\% $\\uparrow$ & 5\\% $\\uparrow$ & 10\\% $\\uparrow$ \\\\', '\\midrule'] + rows + \
            ['\\bottomrule', '\\end{tabular}', '\\end{table}']
    (OUT / 'tab_fpr.tex').write_text('\n'.join(lines), encoding='utf-8')
    # precision at the 1e-4 base rate (largest value over classes and FPR targets) for the text
    best = 0.0
    for k in ('v1', 'v2', 'unsw'):
        for c in R[k]['cfg']['holdout']:
            for f in FPRS:
                if R[k]['joint']:
                    best = max(best, float(np.mean(sweep_vals(k, 'reconstruction', c, f, 'precision_at_base_rate'))))
    mac('maxprecision', f'{100 * best:.1f}')
    mac('fprtarget-low', f'{100 * float(FPRS[0]):.1f}')
    for _f in ('0.001', '0.010'):
        _v = [e['zeroday']['reconstruction'][c]['sweep_extended'][_f]['actual_fpr'] for e in R['unsw']['joint'].values() for c in R['unsw']['cfg']['holdout']]
        mac('fprreal-unsw-' + _f.replace('.', 'p'), f'{100 * np.mean(_v):.2f}')
    for k in ('v1', 'v2', 'unsw'):
        if not R[k]['joint']:
            continue
        for c in R[k]['cfg']['holdout']:
            for f in FPRS:
                tag = str(f).replace('.', 'p')
                mac(f'tpr-{k}-{c}-{tag}', f'{100 * np.mean(sweep_vals(k, "reconstruction", c, f)):.1f}')
                mac(f'prec-{k}-{c}-{tag}', f'{100 * np.mean(sweep_vals(k, "reconstruction", c, f, "precision_at_base_rate")):.2f}')


def head_table():
    rows = []
    for k in ('v1', 'v2', 'unsw'):
        e = R[k]
        if not e['joint']:
            continue
        groups = ['benign', 'known_attacks'] + e['cfg']['holdout']
        for g in groups:
            vals_ = {}
            for fld in ('flagged_by_reconstruction', 'classifier_predicts_attack', 'flagged_only',
                        'classifier_attack_only', 'flagged_and_classifier_attack', 'neither', 'alert_either_head'):
                vals_[fld] = np.mean([x['head_combination'][g][fld] for x in e['joint'].values()])
                mac(f'heads-{k}-{g}-{fld}', f'{100 * vals_[fld]:.1f}')
            gl = {'benign': 'Benign', 'known_attacks': 'Known attacks'}.get(g, SHORT.get(g, g))
            rows.append(f"{CFG_LABEL[k]} & {gl} & " + ' & '.join(f"{100 * vals_[f]:.1f}" for f in
                        ('flagged_by_reconstruction', 'classifier_predicts_attack', 'flagged_and_classifier_attack',
                         'flagged_only', 'classifier_attack_only', 'neither', 'alert_either_head')) + ' \\\\')
    lines = ['\\begin{table*}[htbp]', '\\centering', '\\scriptsize',
             '\\caption{Interaction of the two heads at the \\V{cfg-pct}th-percentile threshold.}', '\\label{tab:heads}',
             '\\begin{tabular}{llccccccc}', '\\toprule',
             'Config. & Group & Flag & Attack & Flag+Attack & Flag only & Attack only & Neither & Flag or Attack \\\\',
             '\\midrule'] + rows + ['\\bottomrule', '\\end{tabular}', '\\end{table*}']
    (OUT / 'tab_heads.tex').write_text('\n'.join(lines), encoding='utf-8')


def extra_macros():
    import zd_common as Z
    # class-size ratio, parameter counts, typical training time
    nor, wor = None, None
    mac('unsw-ratio', str(int(round((int(MACROS['ntot-Normal'].replace('{,}', '')) /
                                      int(MACROS['ntot-Worms'].replace('{,}', ''))), -1))))
    for tag, ds, runs in (('cic', 'CICIDS2017', ('v1_joint', 'v2_joint')), ('unsw', 'UNSW-NB15', ('joint',))):
        secs, params = [], None
        for r in runs:
            for d in sorted((C.RUNS / ds / r).glob('seed_*')) if (C.RUNS / ds / r).exists() else []:
                f = d / 'metrics' / 'run_summary.json'
                if f.exists():
                    j = json.load(open(f))
                    secs.append(j['train_seconds'])
                    params = j['parameters']
        if params:
            mac(f'params-{tag}', thousands(params))
            mac(f'trainmin-{tag}', str(int(round(float(np.median(secs)) / 60))))
    for k, name in (('v1', 'cicids_v1'), ('v2', 'cicids_v2'), ('unsw', 'unsw')):
        b = R[k]['baselines']
        if not b:
            continue
        p_ = b['methods']['isolation_forest_tuned']['params']
        mac(f'iftuned-{k}', f"{p_['n_estimators']} trees, subsample {p_['max_samples']}, feature fraction {p_['max_features']}")
        mac(f'knnk-{k}', str(b['methods']['knn_distance']['params']['k']))


def sensitivity():
    """Feature order, class weighting and checkpoint selection, compared on matched seeds."""
    def loadv(ds, run, fname='eval.json'):
        return C.load_runs(ds, run, fname)

    groups = [
        ('unsw', 'UNSW-NB15', 'joint', ['Worms', 'Shellcode'],
         [('Default (original order, best checkpoint)', 'joint', 'eval.json'),
          ('Reversed feature order', 'order_reversed', 'eval.json'),
          ('Random permutation 1', 'order_perm1', 'eval.json'),
          ('Random permutation 2', 'order_perm2', 'eval.json'),
          ('Class-weighted focal loss', 'joint_cw', 'eval.json'),
          ('Last epoch instead of best', 'joint', 'eval_last.json')]),
        ('v2', 'CICIDS2017', 'v2_joint', ['DDoS', 'DoS Hulk'],
         [('Default (original order, best checkpoint)', 'v2_joint', 'eval.json'),
          ('Reversed feature order', 'v2_order_reversed', 'eval.json'),
          ('Random permutation 1', 'v2_order_perm1', 'eval.json'),
           ('Random permutation 2', 'v2_order_perm2', 'eval.json'),
          ('Class-weighted focal loss', 'v2_joint_cw', 'eval.json'),
          ('Last epoch instead of best', 'v2_joint', 'eval_last.json')]),
    ]
    lines = ['\\begin{table*}[htbp]', '\\centering', '\\scriptsize',
             '\\caption{Sensitivity of MambaHybrid to feature order, class weights, and checkpoint choice.}',
             '\\label{tab:sensitivity}', '\\begin{tabular}{llcccc}', '\\toprule',
             'Dataset & Variant & Seeds & AUROC class 1 $\\uparrow$ & AUROC class 2 $\\uparrow$ & Macro F1 $\\uparrow$ \\\\', '\\midrule']
    for gi, (k, ds, base_run, classes, variants) in enumerate(groups):
        variant_evs = []
        for lab, run, fname in variants:
            variant_evs.append((lab, loadv(ds, run, fname)))
        # seeds available for every variant that exists
        avail = [set(ev) for lab, ev in variant_evs if ev]
        common = sorted(set.intersection(*avail)) if avail else []
        c1, c2 = classes
        lines.append(f'\\multicolumn{{6}}{{l}}{{\\textit{{{CFG_LABEL[k]}, class 1 = {SHORT[c1]}, class 2 = {SHORT[c2]}}}}} \\\\')
        default_means = None
        maxshift = 0.0
        ordershift = 0.0
        for lab, ev in variant_evs:
            if not ev:
                lines.append(f' & {lab} & -- & -- & -- & -- \\\\')
                continue
            sub = {sd: ev[sd] for sd in common if sd in ev}
            a1 = [e['zeroday']['reconstruction'][c1]['extended']['auroc'] for e in sub.values()]
            a2 = [e['zeroday']['reconstruction'][c2]['extended']['auroc'] for e in sub.values()]
            mf = [e['known_class_metrics']['macro_f1'] for e in sub.values()]
            if default_means is None:
                default_means = (np.mean(a1), np.mean(a2), np.mean(mf))
            else:
                maxshift = max(maxshift, abs(np.mean(a1) - default_means[0]), abs(np.mean(a2) - default_means[1]))
                if lab.startswith(('Reversed', 'Random permutation')):
                    ordershift = max(ordershift, abs(np.mean(a1) - default_means[0]), abs(np.mean(a2) - default_means[1]))
            lines.append(f' & {lab} & {",".join(map(str, sorted(sub)))} & {cell(*C.ms(a1))} & {cell(*C.ms(a2))} & {cell(*C.ms(mf))} \\\\')
            tag = {'Default (original order, best checkpoint)': 'def', 'Reversed feature order': 'rev',
                   'Random permutation 1': 'p1', 'Random permutation 2': 'p2',
                   'Class-weighted focal loss': 'cw', 'Last epoch instead of best': 'last'}[lab]
            mac(f'sens-{k}-{tag}-f1', f'{np.mean(mf):.3f}')
            mac(f'sens-{k}-{tag}-a1', f'{np.mean(a1):.3f}')
            mac(f'sens-{k}-{tag}-a2', f'{np.mean(a2):.3f}')
        mac(f'sens-maxshift-{k}', f'{maxshift:.3f}')
        mac(f'sens-ordershift-{k}', f'{ordershift:.3f}')
        mac(f'sens-seeds-{k}', ', '.join(map(str, common)))
        if gi < len(groups) - 1:
            lines.append('\\midrule')
    lines += ['\\bottomrule', '\\end{tabular}', '\\end{table*}']
    (OUT / 'tab_sensitivity.tex').write_text('\n'.join(lines), encoding='utf-8')


CLF_SCORES = [('MambaHybrid energy', lambda k, c, key: mh_vals(k, 'energy', c, key)),
              ('MambaHybrid $1-P(\\mathrm{benign})$', lambda k, c, key: mh_vals(k, 'p_attack', c, key)),
              ('XGBoost entropy', lambda k, c, key: base_vals(k, 'xgboost_entropy', c, key)),
              ('XGBoost $1-P(\\mathrm{benign})$', lambda k, c, key: base_vals(k, 'xgboost_p_attack', c, key))]


def fmt_diff(d, ci):
    if ci is None:
        return f'{d:+.3f}'
    sig = '*' if (ci[0] > 0 or ci[1] < 0) else ''
    return f'{d:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]{sig}'


def compare_table():
    """Differences of MambaHybrid reconstruction AUROC to AE-only and to the MLP autoencoder (Welch 95% CI)."""
    nsig_mlp_worse = nsig_mlp_better = nsig_ae_better = nsig_ae_worse = ncases = 0
    b_better = b_worse = 0
    for key, proto, name, label in (('extended', 'A', 'tab_compare_benign', 'tab:compare_benign'),
                                    ('extended_vs_known', 'B', 'tab_compare_known', 'tab:compare_known')):
        rows = []
        for k in ('v1', 'v2', 'v3', 'unsw'):
            if not R[k]['joint']:
                continue
            for c in R[k]['cfg']['holdout']:
                mh = mh_vals(k, 'reconstruction', c, key)
                ae = ae_vals(k, c, key)
                ml = base_vals(k, 'mlp_autoencoder', c, key)
                d1, ci1 = welch(mh, ae) if len(ae) else (float('nan'), None)
                d2, ci2 = welch(mh, ml) if len(ml) else (float('nan'), None)
                best_clf = max(((n, np.mean(fn(k, c, key))) for n, fn in CLF_SCORES if len(fn(k, c, key))),
                               key=lambda t: t[1])
                rows.append(f'{CFG_LABEL[k]} & {SHORT[c]} & {np.mean(mh):.3f} & {fmt_diff(d1, ci1)} & '
                            f'{fmt_diff(d2, ci2)} & {best_clf[0]} ({best_clf[1]:.3f}) \\\\')
                mac(f'cmp-{proto}-{k}-{c}-ae', fmt_diff(d1, ci1))
                mac(f'cmp-{proto}-{k}-{c}-mlp', fmt_diff(d2, ci2))
                mac(f'cmp-{proto}-{k}-{c}-aed', f'{d1:+.3f}')
                mac(f'cmp-{proto}-{k}-{c}-mlpd', f'{d2:+.3f}')
                if proto == 'B' and ci1:
                    b_better += ci1[0] > 0
                    b_worse += ci1[1] < 0
                if proto == 'A':
                    ncases += 1
                    if ci2:
                        nsig_mlp_worse += ci2[1] < 0
                        nsig_mlp_better += ci2[0] > 0
                    if ci1:
                        nsig_ae_better += ci1[0] > 0
                        nsig_ae_worse += ci1[1] < 0
        lines = ['\\begin{table*}[htbp]', '\\centering', '\\scriptsize',
                 '\\caption{' + ('Protocol A' if proto == 'A' else 'Protocol B') +
                 '. Reconstruction AUROC and differences to the two autoencoder controls.}',
                 f'\\label{{{label}}}', '\\begin{tabular}{llcccl}', '\\toprule',
                 'Dataset & Class & MambaHybrid $\\uparrow$ & $\\Delta$ vs.\\ AE only $\\uparrow$ & $\\Delta$ vs.\\ MLP AE $\\uparrow$ & Best classifier score $\\uparrow$ \\\\',
                 '\\midrule'] + rows + ['\\bottomrule', '\\end{tabular}', '\\end{table*}']
        (OUT / f'{name}.tex').write_text('\n'.join(lines), encoding='utf-8')
    mac('cmp-ncases', str(ncases))
    mac('cmp-B-ae-better', str(int(b_better)))
    mac('cmp-B-ae-worse', str(int(b_worse)))
    mac('cmp-B-ae-same', str(ncases - int(b_better) - int(b_worse)))
    mac('cmp-mlp-worse', str(int(nsig_mlp_worse)))
    mac('cmp-mlp-better', str(int(nsig_mlp_better)))
    mac('cmp-mlp-same', str(ncases - int(nsig_mlp_worse) - int(nsig_mlp_better)))
    mac('cmp-ae-better', str(int(nsig_ae_better)))
    mac('cmp-ae-worse', str(int(nsig_ae_worse)))
    mac('cmp-ae-same', str(ncases - int(nsig_ae_better) - int(nsig_ae_worse)))


def postprocess():
    """Layout fixes for the two-column template: wide tables span both columns, tight columns for the sweep."""
    for name in ('tab_heldout', 'tab_known'):
        f = OUT / f'{name}.tex'
        t = f.read_text(encoding='utf-8').replace('\r', '')
        t = t.replace(r'\begin{table}[htbp]', r'\begin{table*}[htbp]').replace(r'\end{table}', r'\end{table*}')
        f.write_text(t, encoding='utf-8')
    f = OUT / 'tab_fpr.tex'
    t = f.read_text(encoding='utf-8').replace('\r', '')
    t = t.replace(r'\scriptsize', r'\scriptsize' + '\n' + r'\setlength{\tabcolsep}{3pt}', 1)
    f.write_text(t, encoding='utf-8')


def data_macros():
    """Facts about the stored arrays (data_checks.py) and ranges over the detectors."""
    d = json.load(open(EXP / 'analysis' / 'data_checks.json', encoding='utf-8'))
    for ds, tag in (('CICIDS2017', 'cic'), ('UNSW-NB15', 'unsw')):
        h = d[ds]['identical_train_test']
        mac(f'{tag}-procdup-test', thousands(h['rows']))
        mac(f'{tag}-procdup-test-same', thousands(h['same_label']))
    mac('cic-clipconst', str(len(d['CICIDS2017']['constant_after_clipping'])))
    mac('cic-clipconst-names', ', '.join(d['CICIDS2017']['constant_after_clipping']))
    for k in ('v1', 'v2', 'unsw'):
        for c in R[k]['cfg']['holdout']:
            every = [float(np.mean(fn(k, c, 'extended'))) for _, fn in METHODS if len(fn(k, c, 'extended'))]
            unsup = [float(np.mean(fn(k, c, 'extended'))) for name, fn in METHODS
                     if MKEY[name] in ('mhrec', 'aeonly', 'mlpae', 'knn', 'iftuned', 'ifpaper') and len(fn(k, c, 'extended'))]
            mac(f'minauc-{c}', f'{min(every):.3f}')
            mac(f'minunsup-{c}', f'{min(unsup):.3f}')
            mac(f'maxunsup-{c}', f'{max(unsup):.3f}')


def allflows_macros():
    f = EXP / 'analysis' / 'unsw_allflows.json'
    if not f.exists():
        return
    d = json.load(open(f))
    classes = list(next(iter(d.values())).keys())
    shifts = []
    for c in classes:
        a0 = [v[c]['auroc_val_test'] for v in d.values()]
        a1 = [v[c]['auroc_all'] for v in d.values()]
        h0 = np.mean([v[c]['ci_half_val_test'] for v in d.values()])
        h1 = np.mean([v[c]['ci_half_all'] for v in d.values()])
        n = list(d.values())[0][c]
        mac(f'allf-{c}-n', thousands(n['n_all']))
        mac(f'allf-{c}-nvt', thousands(n['n_val_test']))
        mac(f'allf-{c}-auroc', f'{np.mean(a1):.3f}')
        mac(f'allf-{c}-auroc-vt', f'{np.mean(a0):.3f}')
        mac(f'allf-{c}-ci', f'{h1:.3f}')
        mac(f'allf-{c}-ci-vt', f'{h0:.3f}')
        shifts.append(abs(np.mean(a1) - np.mean(a0)))
    mac('allf-maxshift', f'{max(shifts):.3f}')


def sci(x):
    """Scientific notation as LaTeX math, for example 6.9e-08 -> $6.9\times10^{-8}$."""
    if x == 0:
        return '$0$'
    m, ex = f'{x:.1e}'.split('e')
    return f'${m}\\times10^{{{int(ex)}}}$'


def equivalence():
    eq = json.load(open(EXP.parent.parent.parent / 'github' / 'MambaHybrid' / 'results' / 'equivalence_check.json'))
    mac('eq-version', eq['official_mamba_ssm_version'])
    rows = []
    allf, allg = [], []
    for impl, lab in (('reference_torchscript', 'TorchScript sequential scan'),
                      ('torch_manual_backward', 'PyTorch scan, explicit backward'),
                      ('triton_fused', 'Fused Triton scan')):
        cs = [c for c in eq['cases'] if c['implementation'] == impl]
        f = max(c['forward_max_rel'] for c in cs)
        g = max(c['all_grad_max_rel'] for c in cs)
        allf.append(f)
        allg.append(g)
        rows.append(f'{lab} & {len(cs)} & {sci(f)} & {sci(g)} \\\\')
        mac(f'eq-fwd-{impl}', sci(f))
        mac(f'eq-grad-{impl}', sci(g))
    mac('eq-fwdmax', sci(max(allf)))
    mac('eq-gradmax', sci(max(allg)))
    mac('eq-ksbias', f"{eq['init_dt_bias_softplus']['ks_pvalue']:.2f}")
    mac('eq-ksweight', f"{eq['init_dt_weight']['ks_pvalue']:.2f}")
    lines = [r'\begin{table}[htbp]', r'\centering', r'\scriptsize',
             r'\caption{Equivalence with the official mamba-ssm block.}',
             r'\label{tab:equivalence}', r'\begin{tabular}{lccc}', r'\toprule',
             r'Implementation & Cases & Output $\downarrow$ & Gradients $\downarrow$ \\', r'\midrule'] + rows + \
            [r'\bottomrule', r'\end{tabular}', r'\end{table}']
    (OUT / 'tab_equivalence.tex').write_text('\n'.join(lines), encoding='utf-8')
    lg = EXP / 'legacy' / 'legacy_comparison.json'
    if lg.exists():
        d = json.load(open(lg))
        v2 = d['v2']
        mac('legacy-v2-aurocdiff', sci(max(v['abs_diff'] for v in v2['zeroday_auroc_test_only'].values())))
        mac('legacy-v2-metricdiff', sci(max(v['abs_diff'] for v in v2['known_class_metrics'].values())))
        mac('legacy-v2-reconrel', sci(v2['recon_error']['benign_mean']['abs_diff']))
        _be = [json.load(open(f))['best_epoch'] for dsn in ('CICIDS2017', 'UNSW-NB15') for f in (C.RUNS / dsn / ('ae_only')).glob('seed_*/metrics/run_summary.json')]
        _er = [json.load(open(f))['epochs_run'] for dsn in ('CICIDS2017', 'UNSW-NB15') for f in (C.RUNS / dsn / ('ae_only')).glob('seed_*/metrics/run_summary.json')]
        mac('ae-best-min', str(min(_be)))
        mac('ae-best-max', str(max(_be)))
        mac('ae-epoch-cap', str(max(_er)))
        mac('dev-slowhttp', f"{DEV['CICIDS2017']['DoS Slowhttptest']['knn_auroc']:.3f}")
        v1 = d['v1']
        mac('legacy-v1-ps-stored', f"{v1['zeroday_auroc_test_only']['PortScan']['stored_official_kernel']:.3f}")
        mac('legacy-v1-ps-ours', f"{v1['zeroday_auroc_test_only']['PortScan']['ours']:.3f}")


if __name__ == '__main__':
    known_table()
    done = {}
    done['A_main'] = auroc_table(
        'tab_auroc_benign', ['v1', 'v2', 'unsw'], 'extended',
        'Zero-day AUROC ($\\uparrow$) against benign test traffic, mean$\\pm$std over seeds.',
        'tab:auroc_benign')
    done['B_main'] = auroc_table(
        'tab_auroc_known', ['v1', 'v2', 'unsw'], 'extended_vs_known',
        'Open-set AUROC ($\\uparrow$) against benign and known-attack test traffic, mean$\\pm$std over seeds.',
        'tab:auroc_known')
    if R['v3']['joint']:
        auroc_table('tab_auroc_family', ['v3'], 'extended_vs_known',
                    'Family-level DoS holdout, open-set AUROC ($\\uparrow$).', 'tab:family')
    dataset_macros()
    value_macros()
    try:
        extra_macros()
    except Exception as ex:
        print('extra_macros skipped', type(ex).__name__, ex)
    for fn in (equivalence, heldout_table, fpr_table, head_table, sensitivity, compare_table):
        try:
            fn()
        except Exception as ex:
            print('skipped', fn.__name__, type(ex).__name__, ex)
        data_macros()
    allflows_macros()
    postprocess()
    write_macros()
    print('tables written to', OUT, sorted(p.name for p in OUT.glob('*.tex')))
