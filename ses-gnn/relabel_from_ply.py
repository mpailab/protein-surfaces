#!/usr/bin/env python3
"""Переразметка: метка переносится с эталонного меша .ply на наши SES-точки.

Мотивация: сравнить обучение на нашей процедуре разметки и на разметке
dMaSIF, перенесённой на те же точки и те же графы. Тем самым отделяется
вклад разметки от вклада представления.

Правило переноса то же, что в статье: для каждой точки ищется ближайшая
вершина .ply; если она ближе gate, метка наследуется (iface > 0.5),
иначе точка получает 0 (--unmatched zero) либо сохраняет старую метку
(--unmatched keep). Цепи без .ply пропускаются и считаются.

Пример:
    python relabel_from_ply.py \
        --graph_dir work/graphs_dmasif_train \
        --ply_dirs /path/train-ply /path/train-ply-missing \
        --out_dir  work/graphs_dmasif_train_ply \
        --gate 1.5
"""
import argparse
import glob
import os

import numpy as np
import torch
from scipy.spatial import cKDTree
from tqdm import tqdm


def read_ply_iface(path):
    with open(path, "rb") as fh:
        n_vert, props = 0, []
        while True:
            line = fh.readline().decode("ascii", "replace").strip()
            if not line:
                continue
            if line.startswith("format") and "ascii" not in line:
                raise ValueError(f"binary ply: {path}")
            if line.startswith("element vertex"):
                n_vert = int(line.split()[-1])
            elif line.startswith("property"):
                props.append(line.split()[-1])
            elif line == "end_header":
                break
        verts = [fh.readline() for _ in range(n_vert)]
    rows = np.array([v.split() for v in verts if v.strip()], dtype=np.float64)
    col = props.index("iface") if "iface" in props else 6
    return rows[:, :3], rows[:, col]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph_dir", required=True)
    ap.add_argument("--ply_dirs", nargs="+", required=True,
                    help="каталоги с .ply; ищутся по порядку")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--gate", type=float, default=1.5)
    ap.add_argument("--unmatched", choices=["zero", "keep"], default="zero")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()

    os.makedirs(a.out_dir, exist_ok=True)
    files = sorted(glob.glob(os.path.join(a.graph_dir, "*.pt")))
    done = skipped = missing = 0
    cover, pos_frac = [], []

    for f in tqdm(files, desc="relabel"):
        base = os.path.basename(f)
        out_path = os.path.join(a.out_dir, base)
        if os.path.exists(out_path) and not a.overwrite:
            skipped += 1
            continue
        ply = None
        for pd in a.ply_dirs:
            cand = os.path.join(pd, base.replace(".pt", ".ply"))
            if os.path.exists(cand):
                ply = cand
                break
        if ply is None:
            missing += 1
            continue

        d = torch.load(f, map_location="cpu", weights_only=False)
        pos = d["pos"].numpy().astype(np.float64)
        old = d["point_gt"].numpy().astype(np.int8)
        mxyz, mif = read_ply_iface(ply)
        dist, idx = cKDTree(mxyz).query(pos, k=1, workers=-1)
        near = dist <= a.gate
        new = np.where(near, (mif[idx] > 0.5).astype(np.int8),
                       old if a.unmatched == "keep" else 0).astype(np.int8)

        d["point_gt_old"] = d["point_gt"]
        d["point_gt"] = torch.from_numpy(new)
        # Остаточную метку пересчитываем из новых точечных (max по остатку):
        # иначе residue_gt остаётся от прежней разметки и расходится с точками.
        if "residue_id" in d and "num_residues" in d:
            rid = d["residue_id"].long()
            n_res = int(d["num_residues"])
            res = torch.zeros(n_res, dtype=torch.long)
            res.scatter_reduce_(0, rid, torch.from_numpy(new).long(),
                                reduce="amax", include_self=True)
            d["residue_gt"] = res
        d["label_rule"] = f"transferred_ply_gate{a.gate}_{a.unmatched}"
        d["match_tol"] = float(a.gate)
        torch.save(d, out_path)

        cover.append(float(near.mean()))
        pos_frac.append(float(new.mean()))
        done += 1

    print(f"готово: {done}, пропущено (уже есть): {skipped}, без .ply: {missing}")
    if cover:
        print(f"доля покрытых точек: медиана {np.median(cover):.3f}")
        print(f"доля интерфейса: медиана {np.median(pos_frac):.3f} "
              f"(раньше на этих же цепях была выше)")


if __name__ == "__main__":
    main()
