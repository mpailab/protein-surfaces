#!/usr/bin/env python3
"""
check_edges.py

Проверка: являются ли существующие графы v1 (обрезанные, max_num_neighbors=32)
или v2 (полные, max_num_neighbors=1000).

Считает рёбра/узел по масштабам (0-2, 2-4, 4-8 Å) и сравнивает с эталоном,
пересчитанным через build_multiscale_graph на тех же pos/norms.

Ожидания (из вашего анализа на 20 белках):
    v1: local ~19.9 | mid ~5   | global ~2   | итого ~27
    v2: local ~19.9 | mid ~10  | global ~10  | итого ~40

Использование:
    python check_edges.py --dir ./processed/graphs_deepppips_train_labeled --n 50
    python check_edges.py --dir ./processed/graphs_deepppips_test_labeled  --n 50
"""

import os
import glob
import argparse
import numpy as np
import torch
from torch_cluster import radius_graph

import build_graphs as bg   # используем ровно тот же код, что и сборщик


def scale_of(d):
    """Разбивает рёбра по масштабам по длине ребра."""
    out = {'local': 0, 'mid': 0, 'global': 0, 'far': 0}
    if d.numel() == 0:
        return out
    d = d.numpy()
    out['local'] = int((d < 2.0).sum())
    out['mid'] = int(((d >= 2.0) & (d < 4.0)).sum())
    out['global'] = int(((d >= 4.0) & (d < 8.0)).sum())
    out['far'] = int((d >= 8.0).sum())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', required=True)
    ap.add_argument('--n', type=int, default=50, help='сколько файлов проверить')
    ap.add_argument('--rebuild', action='store_true',
                    help='пересчитать эталон через build_multiscale_graph (медленнее)')
    ap.add_argument('--max_neighbors', type=int, default=1000)
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.dir, '*.pt')))[:args.n]
    print(f'Проверяю {len(files)} файлов из {args.dir}\n')

    rows = []
    for f in files:
        g = torch.load(f, map_location='cpu', weights_only=False)
        pos = g['pos'].float()
        norms = g.get('norms')
        N = pos.shape[0]
        ei = g['edge_index']
        E = ei.shape[1]

        src, dst = ei
        dist = (pos[src] - pos[dst]).norm(dim=1)
        sc = scale_of(dist)

        rec = {
            'id': os.path.splitext(os.path.basename(f))[0],
            'N': N, 'E': E, 'epn': E / N,
            'local': sc['local'] / N,
            'mid': sc['mid'] / N,
            'global': sc['global'] / N,
            'far': sc['far'] / N,
        }

        if args.rebuild and norms is not None:
            ei2, ea2 = bg.build_multiscale_graph(
                pos, norms.float(),
                r_local=2.0, r_mid=4.0, r_global=8.0,
                k_mid=10, k_global=10, sigma=3.0,
                max_neighbors=args.max_neighbors)
            rec['E_rebuilt'] = ei2.shape[1]
            rec['epn_rebuilt'] = ei2.shape[1] / N
            # совпадение множеств рёбер (как неориентированных пар)
            a = {tuple(sorted(x)) for x in ei.T.tolist()}
            b = {tuple(sorted(x)) for x in ei2.T.tolist()}
            rec['edge_jaccard'] = len(a & b) / max(1, len(a | b))

        rows.append(rec)

    epn = np.array([r['epn'] for r in rows])
    print(f"edges/node : mean={epn.mean():.2f}  median={np.median(epn):.2f} "
          f"min={epn.min():.2f} max={epn.max():.2f}")
    print(f"по масштабам (на узел, среднее):")
    for k in ['local', 'mid', 'global', 'far']:
        v = np.array([r[k] for r in rows])
        print(f"   {k:7s}: {v.mean():6.2f}")

    print("\nВердикт по среднему edges/node:")
    m = epn.mean()
    if m < 32:
        print(f"   {m:.1f} < 32  →  это v1 (обрезанные рёбра, max_num_neighbors=32)")
    elif m < 37:
        print(f"   {m:.1f}  ≈ 32-37 →  пограничное; смотрите разбивку по масштабам")
    else:
        print(f"   {m:.1f} ≥ 37  →  похоже на v2 (полные рёбра)")

    g_mid = np.mean([r['mid'] for r in rows])
    g_glob = np.mean([r['global'] for r in rows])
    print(f"\nКлючевой признак (глобальный масштаб 4-8 Å): {g_glob:.2f} рёбер/узел")
    if g_glob < 5:
        print("   < 5  →  глобальный масштаб фактически НЕ работает (v1-симптом)")
    else:
        print("   ≥ 5  →  глобальный масштаб работает")

    if args.rebuild:
        j = np.mean([r['edge_jaccard'] for r in rows if 'edge_jaccard' in r])
        epr = np.mean([r['epn_rebuilt'] for r in rows if 'epn_rebuilt' in r])
        print(f"\nСверка с пересборкой (max_neighbors={args.max_neighbors}):")
        print(f"   edges/node rebuilt = {epr:.2f}")
        print(f"   Jaccard множеств рёбер = {j:.3f}"
              f"  ({'совпадает' if j > 0.95 else 'РАСХОДИТСЯ'})")

    print("\nПо файлам (первые 10):")
    for r in rows[:10]:
        print(f"   {r['id']:14s} N={r['N']:6d} E={r['E']:7d} "
              f"epn={r['epn']:5.1f}  (loc {r['local']:.1f} / "
              f"mid {r['mid']:.1f} / glob {r['global']:.1f})")


if __name__ == '__main__':
    main()
