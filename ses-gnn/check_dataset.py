#!/usr/bin/env python3
"""
check_dataset.py

Инвентаризация состава DeepPPISP-графов:
  - сколько файлов, сколько уникальных PDB ID и цепей
  - к каким исходным наборам относятся (Dset_186 / Dset_72 / PDBset_164)
  - дубликаты PDB ID
  - утечка между train и test (пересечение PDB ID)
  - распределение длин, pos_ratio (point / residue)
  - покрытие: есть ли белки, для которых нет структуры

Использование:
    python check_dataset.py --train ./processed/graphs_deepppips_train_labeled \
                            --test  ./processed/graphs_deepppips_test_labeled \
                            --out   ./dataset_report.json
"""

import os
import glob
import json
import argparse
from collections import Counter, defaultdict

import numpy as np
import torch


def scan(path_dir):
    files = sorted(glob.glob(os.path.join(path_dir, '*.pt')))
    recs = []
    for f in files:
        sid = os.path.splitext(os.path.basename(f))[0]
        try:
            g = torch.load(f, map_location='cpu', weights_only=False)
        except Exception as e:
            recs.append({'sid': sid, 'error': str(e)})
            continue

        parts = sid.split('_')
        pdb = parts[0].lower() if parts else sid
        # цепи: всё после первого '_' (может быть 'A', 'AB', 'A_B' и т.п.)
        chains = '_'.join(parts[1:]) if len(parts) > 1 else ''

        r = {
            'sid': sid,
            'pdb': pdb,
            'chains': chains,
            'n_points': int(g['pos'].shape[0]) if 'pos' in g else None,
            'n_residues': int(g.get('num_residues', 0)),
            'has_x': 'x' in g,
            'x_dim': int(g['x'].shape[1]) if 'x' in g else None,
            'n_edges': int(g['edge_index'].shape[1]),
            'epn': (float(g['edge_index'].shape[1] / g['pos'].shape[0])
                    if 'pos' in g and g['pos'].shape[0] else None),
            'mode': g.get('mode'),
            'ligand_chains': g.get('ligand_chains'),
            'receptor_chains': g.get('receptor_chains'),
        }
        if 'point_gt' in g:
            r['pos_ratio_point'] = float(g['point_gt'].float().mean())
        if 'residue_gt' in g:
            r['pos_ratio_residue'] = float(g['residue_gt'].float().mean())
        recs.append(r)
    return recs


def summarize(name, recs):
    ok = [r for r in recs if 'error' not in r]
    err = [r for r in recs if 'error' in r]
    pdbs = [r['pdb'] for r in ok]
    dup = {k: v for k, v in Counter(pdbs).items() if v > 1}

    print(f'\n=== {name} ===')
    print(f'  файлов:        {len(recs)}  (ok={len(ok)}, error={len(err)})')
    print(f'  уникальные PDB: {len(set(pdbs))}')
    if dup:
        print(f'  ⚠️  PDB с несколькими записями: {len(dup)}')
        for k, v in list(dup.items())[:8]:
            print(f'       {k}: {v}')
    else:
        print('  ✅ дубликатов PDB по ID нет')

    if ok:
        npts = np.array([r['n_points'] for r in ok if r['n_points']])
        nres = np.array([r['n_residues'] for r in ok if r['n_residues']])
        pp = np.array([r['pos_ratio_point'] for r in ok if 'pos_ratio_point' in r])
        pr = np.array([r['pos_ratio_residue'] for r in ok if 'pos_ratio_residue' in r])
        epn = np.array([r['epn'] for r in ok if r['epn']])
        nox = sum(1 for r in ok if not r['has_x'])

        print(f'  точек/белок:   mean={npts.mean():.0f} median={np.median(npts):.0f} '
              f'min={npts.min():.0f} max={npts.max():.0f}')
        print(f'  остатков:      mean={nres.mean():.0f} median={np.median(nres):.0f} '
              f'min={nres.min():.0f} max={nres.max():.0f}')
        if pp.size:
            print(f'  pos_ratio точ: mean={pp.mean():.3f} median={np.median(pp):.3f}')
        if pr.size:
            print(f'  pos_ratio ост: mean={pr.mean():.3f} median={np.median(pr):.3f}')
        print(f'  edges/node:    mean={epn.mean():.2f}')
        print(f'  без x:         {nox}')
        # вырожденные
        if pr.size:
            deg = int(((pr < 0.01) | (pr > 0.99)).sum())
            print(f'  вырожденные (residue pos_ratio <1% или >99%): {deg}')
        # режимы
        modes = Counter(r.get('mode') for r in ok)
        print(f'  mode: {dict(modes)}')
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--train', required=True)
    ap.add_argument('--test', required=True)
    ap.add_argument('--out', default='dataset_report.json')
    args = ap.parse_args()

    tr = scan(args.train)
    te = scan(args.test)
    ok_tr = summarize('TRAIN', tr)
    ok_te = summarize('TEST', te)

    pdb_tr = {r['pdb'] for r in ok_tr}
    pdb_te = {r['pdb'] for r in ok_te}
    inter = pdb_tr & pdb_te
    print(f'\n=== УТЕЧКА train ↔ test ===')
    print(f'  PDB в train: {len(pdb_tr)}, в test: {len(pdb_te)}')
    if inter:
        print(f'  ❌ пересечение по PDB ID: {len(inter)}')
        for x in sorted(inter)[:15]:
            print(f'       {x}')
    else:
        print('  ✅ пересечения по PDB ID нет')

    # полный sid-уровень
    sid_tr = {r['sid'] for r in ok_tr}
    sid_te = {r['sid'] for r in ok_te}
    if sid_tr & sid_te:
        print(f'  ❌ одинаковые sid: {len(sid_tr & sid_te)}')

    report = {'train': tr, 'test': te,
              'leak_pdb': sorted(inter),
              'n_train': len(ok_tr), 'n_test': len(ok_te)}
    with open(args.out, 'w') as f:
        json.dump(report, f, indent=2)
    print(f'\n💾 {args.out}')


if __name__ == '__main__':
    main()
