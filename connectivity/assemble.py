import argparse
from pathlib import Path
import numpy as np
from scipy.io import loadmat
from connectivity import features

import re


def index_files(folder, pattern):
    found = {}
    for path in sorted(folder.glob(pattern)):
        key = path.stem
        group = path.relative_to(folder).parts[0]
        if not re.fullmatch(r'[123]_\d+_\d+', key) or key.split('_')[0] != group:
            raise ValueError(f"Unexpected group or filename: {path}")
        if key in found:
            raise ValueError(f"Duplicate trial: {key}")
        found[key] = path
    return found


def require_keys(expected, actual, stage):
    missing = expected - set(actual)
    extra = set(actual) - expected
    if missing or extra:
        raise ValueError(f"{stage}: missing {len(missing)} {sorted(missing)[:3]}, "
                         f"unexpected {len(extra)} {sorted(extra)[:3]}")


def audit(src, metric, condition, band, window, step):
    manifest = src / f'trials_{condition}.txt'
    keys = manifest.read_text(encoding='utf-8-sig').splitlines()
    expected = set(keys)
    if not keys or len(expected) != len(keys) or any(
            not re.fullmatch(r'[123]_\d+_\d+', k) for k in keys):
        raise ValueError(f'Empty, repeated or malformed trial IDs in {manifest}')
    if len({tuple(map(int,k.split('_'))) for k in keys}) != len(keys):
        raise ValueError('Duplicate numeric trial IDs')
    stages = [('matrices', '*/*.mat'), ('parcel_set', '*/*.set'),
              ('networks', '*/*.mat'), ('filtered', f'*/{band}/*.mat')]
    for stage, pattern in stages:
        require_keys(expected,index_files(src/stage/condition,pattern),stage)
    base=src/'kdede'/f'win{window}_step{step}'/condition
    trials=index_files(base,f'*/{band}/*.mat')
    require_keys(expected,trials,'kdede')
    if metric in ('MI','wpli','lowpower'):
        path=src/metric/f'{window}ms_{step}ms'/condition
        require_keys(expected,index_files(path,f'*/{band}/*.mat'),metric)
    return sorted(trials.values())


def build(src,dst,metric,condition,band,window,step):
    trials=audit(src,metric,condition,band,window,step)
    if metric not in ('kdede','MI','wpli','lowpower') and (window,step)!=(200,50):
        raise ValueError("Python connectivity features require 200/50 ms.")
    shape=(7 if metric in ('kdede','lowpower') else 21,(1000-window)//step+1)
    values,ids,labels,keys=[],[],[],[]
    for file in trials:
        group,sid,trial=file.stem.split('_')
        assert group==file.parent.parent.name
        ids.append(group+'_'+sid)
        labels.append(int(group))
        keys.append(file.stem)
        if metric=='kdede':
            data=loadmat(file)['DE']
        elif metric in ('MI','wpli','lowpower'):
            fn=src/metric/f'{window}ms_{step}ms'/condition/group/band/file.name
            data=loadmat(fn)[dict(MI='MI',wpli='wPLI',lowpower='logPower')[metric]]
            if data.ndim==3:
                data=data[np.triu_indices(7,1)]
        else:
            assert (window,step)==(200,50)
            fn=src/'filtered'/condition/group/band/file.name
            data=features(loadmat(fn)['Value'].astype(float))[metric]
        if data.shape != shape or not np.isfinite(data).all():
            raise ValueError(f'{metric}: expected finite {shape} values for {file.name}, got {data.shape}')
        values.append(data)
    if len(keys)!=len(set(keys)):raise ValueError('Duplicate trial')
    np.savez_compressed(dst,X=np.stack(values),uid=ids,group=labels,trial=keys)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('src',type=Path)
    parser.add_argument('dst')
    parser.add_argument('--metric',default='kdede')
    parser.add_argument('--condition',default='consistent')
    parser.add_argument('--band',default='gamma')
    parser.add_argument('--window',type=int,default=200)
    parser.add_argument('--step',type=int,default=50)
    parser.add_argument('--check-only',action='store_true')
    args=vars(parser.parse_args())
    if args.pop('check_only'):
        args.pop('dst')
        print(len(audit(**args)), 'trial IDs matched across processing steps')
    else:
        build(**args)
