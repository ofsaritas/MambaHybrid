"""Generate the revision experiment configs from the original CICIDS2017 v2 config."""
import copy
import yaml

import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = str(HERE.parent / 'multi' / 'configs' / 'hybrid_cicids2017_smote_v2.yaml')
OUT = str(HERE / 'configs')
RUNS = str(HERE / 'runs')
DATA = os.environ.get('MH_DATA_ROOT', 'data/processed')

UNSW = str(HERE / 'data' / 'UNSW-NB15_catscaled')
base = yaml.safe_load(open(BASE, encoding='utf-8'))
base['outputs'] = {'root': RUNS, 'run_name': 'joint'}
base['training']['class_weights'] = False


def make(name, dataset, processed, benign, holdout, cw=False):
    c = copy.deepcopy(base)
    c['dataset']['name'] = dataset
    c['dataset']['processed_dir'] = processed if Path(processed).is_absolute() else f'{DATA}/{processed}'
    c['hybrid']['benign_label'] = benign
    c['hybrid']['zeroday_holdout_classes'] = holdout
    c['training']['class_weights'] = cw
    if dataset == 'UNSW-NB15':
        c['dataset']['raw_dir'] = 'data/raw/UNSW-NB15'
        c['preprocess']['smote']['enabled'] = False   # arrays were prepared without SMOTE
    with open(f'{OUT}/{name}.yaml', 'w', encoding='utf-8') as f:
        yaml.safe_dump(c, f, sort_keys=False)


make('cicids_v1', 'CICIDS2017', 'CICIDS2017_smote3', 'BENIGN', ['Bot', 'PortScan'])
make('cicids_v2', 'CICIDS2017', 'CICIDS2017_smote3', 'BENIGN', ['DDoS', 'DoS Hulk'])
make('cicids_v3_dosfamily', 'CICIDS2017', 'CICIDS2017_smote3', 'BENIGN',
     ['DDoS', 'DoS Hulk', 'DoS GoldenEye', 'DoS slowloris', 'DoS Slowhttptest'])
make('cicids_v2_cw', 'CICIDS2017', 'CICIDS2017_smote3', 'BENIGN', ['DDoS', 'DoS Hulk'], cw=True)
make('unsw', 'UNSW-NB15', UNSW, 'Normal', ['Worms', 'Shellcode'])
make('unsw_cw', 'UNSW-NB15', UNSW, 'Normal', ['Worms', 'Shellcode'], cw=True)
print('configs written')
