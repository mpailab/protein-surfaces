#!/usr/bin/env python3
"""
build_sets.py

Строит ПРАВИЛЬНЫЕ v2-графы для правильных множеств DeepPPISP.

Источник истины — pkl-метки (dset186/72/164), а НЕ имена каталогов
(в проекте каталог "_test_" содержит обучающие наборы — проверено map_sets.py).

Что делает:
  1. Сканирует все существующие .pt (train_dir + test_dir), строит карту sid -> путь
     и определяет принадлежность белка к Dset по совпадению residue_gt с pkl.
  2. Пересобирает граф v2 (multiscale, max_neighbors=1000) из поля 'pos'/'norms',
     сохраняя ВСЕ прочие поля (x, residue_gt, point_gt, residue_id, num_residues).
  3. Раскладывает результат по трём каталогам:
        out/train/  = (Dset186 ∪ Dset72) − Dset164
        out/val/    = protein-level 15% из train
        out/test/   = Dset164
  4. Пишет manifest.json со счётом по наборам и распределениями.

Использование:
    python build_sets.py \
        --pkl186 dset186_label.pkl --pkl72 dset72_label.pkl --pkl164 dset164_label.pkl \
        --src_dirs ./processed/graphs_deepppips_train_labeled ./processed/graphs_deepppips_test_labeled \
        --out_root ./processed/deepppips_v2sets \
        --val_frac 0.15 --seed 42

Затем:
    python train_deepppips.py \
        --train_dir ./processed/deepppips_v2sets/train \
        --val_dir   ./processed/deepppips_v2sets/val \
        --test_dir  ./processed/deepppips_v2sets/test \
        --out_dir   ./logs/deepppips_8L_v2 ...
"""

import os
import glob
import json
import pickle
import hashlib
import argparse
from collections import defaultdict

import numpy as np
import torch
from tqdm import tqdm

import build_graphs as bg


# ─────────────────────────────────────────────────────────────
def load_arrays(path):
    with open(path, 'rb') as f:
        obj = pickle.load(f)
    if isinstance(obj, dict):
        return [np.asarray(v) for v in obj.values()]
    out = []
    for x in obj:
        if isinstance(x, (list, tuple, np.ndarray)):
            out.append(np.asarray(x))
        elif isinstance(x, dict):
            for k in ('label', 'labels', 'y', 'gt'):
                if k in x:
                    out.append(np.asarray(x[k])); break
    return out


def key_of(arr):
    a = np.asarray(arr).flatten().astype(np.float32)
    h = hashlib.md5(np.round(a, 4).tobytes()).hexdigest()[:16]
    return (int(a.size), h)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pkl186', required=True)
    ap.add_argument('--pkl72', required=True)
    ap.add_argument('--pkl164', required=True)
    ap.add_argument('--src_dirs', nargs='+', required=True)
    ap.add_argument('--out_root', required=True)
    ap.add_argument('--val_frac', type=float, default=0.15)
    ap.add_argument('--seed', type=int, default=42)

    ap.add_argument('--r_local', type=float, default=2.0)
    ap.add_argument('--r_mid', type=float, default=4.0)
    ap.add_argument('--r_global', type=float, default=8.0)
    ap.add_argument('--k_mid', type=int, default=10)
    ap.add_argument('--k_global', type=int, default=10)
    ap.add_argument('--sigma', type=float, default=3.0)
    ap.add_argument('--max_neighbors', type=int, default=1000)
    ap.add_argument('--overwrite', action='store_true')
    ap.add_argument('--v2_min_epn', type=float, default=30.0,
                    help='Минимум edges/node, ниже — подозрение на v1 '
                         '(v1 ≈ 27, v2 ≈ 40)')
    args = ap.parse_args()

    # ── 1. индекс наборов ──
    I186 = {key_of(a) for a in load_arrays(args.pkl186)}
    I72 = {key_of(a) for a in load_arrays(args.pkl72)}
    I164 = {key_of(a) for a in load_arrays(args.pkl164)}
    print(f'Наборы: 186={len(I186)} 72={len(I72)} 164={len(I164)}')

    # ── 2. карта sid -> исходный .pt ──
    src = {}
    for d in args.src_dirs:
        fs = sorted(glob.glob(os.path.join(d, '*.pt')))
        print(f'  {d}: {len(fs)} файлов')
        for f in fs:
            sid = os.path.splitext(os.path.basename(f))[0]
            if sid in src:
                print(f'  ⚠️  дубль sid {sid} в {d} — оставляю первый')
                continue
            src[sid] = f
    print(f'Всего уникальных графов: {len(src)}')

    # ── 3. классификация ──
    by_set = {'186': [], '72': [], '164': [], 'unmatched': []}
    for sid, f in tqdm(src.items(), desc='Классификация'):
        g = torch.load(f, map_location='cpu', weights_only=False)
        if 'residue_gt' not in g:
            by_set['unmatched'].append(sid); continue
        k = key_of(g['residue_gt'].numpy())
        tag = []
        if k in I186: tag.append('186')
        if k in I72: tag.append('72')
        if k in I164: tag.append('164')
        if not tag:
            by_set['unmatched'].append(sid)
        else:
            for t in tag:
                by_set[t].append(sid)

    print('\nКлассификация: ' + ', '.join(f'{k}={len(v)}' for k, v in by_set.items()))

    test_ids = sorted(by_set['164'])
    pool = sorted((set(by_set['186']) | set(by_set['72'])) - set(test_ids))

    rng = np.random.RandomState(args.seed)
    sh = list(pool); rng.shuffle(sh)
    n_val = max(1, int(round(len(sh) * args.val_frac)))
    val_ids = sorted(sh[:n_val])
    train_ids = sorted(sh[n_val:])

    print(f'\nСплит: train={len(train_ids)} val={len(val_ids)} test={len(test_ids)}')

    # ── 4. проверка v2 и раскладка по сплитам (БЕЗ перестройки графов) ──
    print(f'\n── Проверка v2 ──')

    EXPECT_EPN = float(args.v2_min_epn)

    bad_edges = []
    bad_version = []
    epn_all = []
    glob_all = []

    for sid in tqdm(sorted(src), desc='Проверка v2'):
        g = torch.load(src[sid], map_location='cpu', weights_only=False)

        ver = g.get('graph_version')
        if ver != 'v2_multiscale':
            bad_version.append((sid, ver))

        if 'edge_index' not in g or 'edge_attr' not in g:
            bad_edges.append((sid, 'нет edge_index/edge_attr'))
            continue
        ei = g['edge_index']
        N = int(g['pos'].shape[0])
        E = int(ei.shape[1])
        if E < N:
            bad_edges.append((sid, f'E={E} < N={N}'))
            continue

        epn = E / max(1, N)
        epn_all.append(epn)

        pos = g['pos'].float()
        dist = (pos[ei[0]] - pos[ei[1]]).norm(dim=1)
        glob_frac = float((dist >= 4).float().mean())
        glob_all.append(glob_frac)

        if epn < EXPECT_EPN:
            bad_edges.append(
                (sid, f'epn={epn:.1f} < {EXPECT_EPN:.1f} (похоже на v1)'))
        elif glob_frac < 0.05:
            bad_edges.append(
                (sid, f'глобальных рёбер {glob_frac:.1%} (нет масштаба 4–8 Å)'))

    if epn_all:
        epn_a = np.array(epn_all)
        gl_a = np.array(glob_all)
        print(f'  edges/node: min={epn_a.min():.1f} median={np.median(epn_a):.1f} '
              f'max={epn_a.max():.1f}')
        print(f'  глобальные рёбра (>=4 Å): median={np.median(gl_a):.1%}')

    if bad_version:
        print(f'  ❌ Не v2_multiscale: {len(bad_version)}')
        for sid, v in bad_version[:10]:
            print(f'     {sid}: graph_version={v!r}')

    if bad_edges:
        print(f'  ❌ Проблемные графы: {len(bad_edges)} '
              f'из {len(src)}')
        for sid, e in bad_edges[:10]:
            print(f'     {sid}: {e}')
    elif not bad_version:
        print(f'  ✅ Все {len(src)} графов v2_multiscale с multiscale-рёбрами')

    if bad_edges or bad_version:
        print('\n  Раскладка остановлена: сначала проверьте проблемные графы.')
        return

    stats = defaultdict(list)
    for split_name, ids in [('train', train_ids), ('val', val_ids), ('test', test_ids)]:
        out_dir = os.path.join(args.out_root, split_name)
        os.makedirs(out_dir, exist_ok=True)
        print(f'\n── {split_name}: {len(ids)} ──')
        for sid in tqdm(ids, desc=split_name):
            out_path = os.path.join(out_dir, f'{sid}.pt')
            if os.path.exists(out_path) and not args.overwrite:
                continue

            g = torch.load(src[sid], map_location='cpu', weights_only=False)
            pos = g['pos'].float()
            ei = g['edge_index']
            E = int(ei.shape[1])
            N = int(pos.shape[0])

            torch.save(g, out_path)

            stats[split_name].append({
                'sid': sid,
                'N': N,
                'E': E,
                'epn': float(E / max(1, N)),
                'pos_ratio_point': float(g['point_gt'].float().mean()) if 'point_gt' in g else None,
                'pos_ratio_res': float(g['residue_gt'].float().mean()),
            })

    # ── 5. отчёт ──
    manifest = {'splits': {'train': train_ids, 'val': val_ids, 'test': test_ids},
                'counts': {k: len(v) for k, v in by_set.items()},
                'unmatched': by_set['unmatched'],
                'graph_params': {k: getattr(args, k) for k in
                                 ['r_local', 'r_mid', 'r_global', 'k_mid',
                                  'k_global', 'sigma', 'max_neighbors']},
                'stats': stats}
    with open(os.path.join(args.out_root, 'manifest.json'), 'w') as f:
        json.dump(manifest, f, indent=2)

    print('\n=== Итоговая проверка ===')
    for sp in ['train', 'val', 'test']:
        s = stats[sp]
        if not s:
            continue
        epn = np.array([r['epn'] for r in s])
        pr = np.array([r['pos_ratio_res'] for r in s])
        print(f'{sp:5s} n={len(s):4d} | edges/node={epn.mean():.1f} | '
              f'res_pos={pr.mean():.3f}')
    print(f'\n💾 {os.path.join(args.out_root, "manifest.json")}')


if __name__ == '__main__':
    main()
