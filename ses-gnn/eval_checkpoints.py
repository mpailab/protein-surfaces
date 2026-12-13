#!/usr/bin/env python3
"""Оценка сохранённых чекпоинтов: ROC-AUC и PR-AUC на валидации и тесте.

Зачем: прогон писал только одну метрику (по --select_metric). ROC-AUC
валидации не сохранялся, а с dMaSIF сравнивать надо именно ROC-AUC.
Чекпоинты (--save_every_epoch) лежат на диске — метрики досчитываются
без переобучения.

ВАЖНО про совместимость моделей. В v2 forward пост-LN, в v3 — pre-LN.
Загружать веса v2 в класс v3 нельзя: параметры совпадут, а вычисления нет.
Поэтому реализация выбирается аргументом --impl (v2 | v3) или угадывается
по каталогу прогона.

Про память. Крупные тестовые цепи (до 43k точек, 1.7M рёбер) на GPU
не влезают при 8 слоях внимания. Поэтому:
  * валидация — на --device (по умолчанию cuda);
  * тест — на CPU, и только для лучших чекпоинтов (--test_top, по умолчанию 1);
  * любая ошибка памяти на одном графе переводит его на CPU и повторяет.

Запуск:
    python eval_checkpoints.py --run_dir logs/main_v2 --impl v2 --test_top 3
    python eval_checkpoints.py --run_dir logs/main_v2 --impl v2 --no_test
"""
import argparse
import csv
import glob
import importlib.util
import os
import re
import sys

import numpy as np
import torch
from sklearn.metrics import (average_precision_score, f1_score,
                             matthews_corrcoef, roc_auc_score)

HERE = os.path.dirname(os.path.abspath(__file__))


def load_module(name):
    path = os.path.join(HERE, f'{name}.py')
    if not os.path.exists(path):
        raise SystemExit(f'нет {path}')
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build_model(T, sd, layers):
    """Создаёт модель под чекпоинт, учитывая различия версий."""
    in_dim = sd['lin_in.weight'].shape[1]
    kwargs = dict(in_dim=in_dim, hidden=32, num_layers=layers, heads=4)
    # поле use_local_feats есть только в v3
    try:
        model = T.SimpleGNN(**kwargs, use_local_feats=(in_dim > 14))
    except TypeError:
        model = T.SimpleGNN(**kwargs)
    model.load_state_dict(sd)
    return model


@torch.no_grad()
def predict(model, item, T, device):
    """Скоры и метки для одного графа. При OOM пересчитывает на CPU."""
    if isinstance(item, str):
        item = T.to_data(torch.load(item, map_location='cpu',
                                    weights_only=False))
    try:
        g = item.to(device)
        y = (g.point_gt.float() if 'point_gt' in g
             else g.residue_gt.float()[g.residue_id])
        z = torch.sigmoid(model(g)).float().cpu().numpy()
        yv = y.float().cpu().numpy()
        del g
        return z, yv
    except (RuntimeError, torch.cuda.OutOfMemoryError):
        if device.type == 'cpu':
            raise
        if device.type == 'cuda':
            torch.cuda.empty_cache()
        g = item.to('cpu')
        y = (g.point_gt.float() if 'point_gt' in g
             else g.residue_gt.float()[g.residue_id])
        z = torch.sigmoid(model.cpu()(g)).float().cpu().numpy()
        yv = y.float().cpu().numpy()
        model.to(device)
        return z, yv


def scores_of(model, items, T, device, tag=''):
    model.eval()
    S, Y = [], []
    for i, it in enumerate(items):
        z, y = predict(model, it, T, device)
        S.append(z)
        Y.append(y)
        if tag and (i + 1) % 50 == 0:
            print(f'    {tag} {i+1}/{len(items)}', flush=True)
    return np.concatenate(S), np.concatenate(Y)


def metrics_at(s, y, thr):
    pred = (s >= thr).astype(np.int8)
    two = len(np.unique(y)) > 1
    return {
        'roc_auc': float(roc_auc_score(y, s)) if two else float('nan'),
        'pr_auc': float(average_precision_score(y, s)) if two else float('nan'),
        'f1': float(f1_score(y, pred, zero_division=0)),
        'mcc': float(matthews_corrcoef(y, pred)),
        'thr': float(thr),
        'pos_ratio': float(y.mean()),
    }


def best_threshold(s, y):
    cand = np.unique(np.quantile(s, np.linspace(0.50, 0.995, 60)))
    best, thr = -2.0, 0.5
    for t in cand:
        m = matthews_corrcoef(y, (s >= t).astype(np.int8))
        if m > best:
            best, thr = m, float(t)
    return thr


def resolve(names_dir, names):
    """Находит файлы по именам в нескольких каталогах."""
    cand = [names_dir,
            names_dir.replace('graphs_', 'labeled_'),
            os.path.dirname(names_dir)]
    out = []
    for nm in names:
        for d in cand:
            p = os.path.join(d, nm)
            if os.path.exists(p):
                out.append(p)
                break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run_dir', required=True)
    ap.add_argument('--train_dir', default='work/graphs_dmasif_train')
    ap.add_argument('--test_dir', default=None)
    ap.add_argument('--impl', choices=['v4'], default='v4',
                    help='реализация модели (одна: v4)')
    ap.add_argument('--layers', type=int, default=8)
    ap.add_argument('--every', type=int, default=1)
    ap.add_argument('--device', default='auto')
    ap.add_argument('--test_top', type=int, default=1,
                    help='тест считать для N лучших по val PR (0 = для всех)')
    ap.add_argument('--no_test', action='store_true')
    ap.add_argument('--out', default=None)
    args = ap.parse_args()

    # ── выбор реализации ─────────────────────────────────────────────
    impl = 'v4'
    mod = 'train_ses_gnn' if impl == 'ses' else f'train_deepppips_lazy_{impl}'
    T = load_module(mod)
    print(f'модуль модели: {mod}')

    dev = torch.device('cuda' if (args.device == 'auto' and
                                  torch.cuda.is_available())
                       else ('cpu' if args.device == 'cpu' else 'cuda'))

    # ── валидация ────────────────────────────────────────────────────
    vlist = os.path.join(args.run_dir, 'val_files.txt')
    if os.path.exists(vlist):
        names = [x.strip() for x in open(vlist, encoding='utf-8') if x.strip()]
        val_files = resolve(args.train_dir, names)
        print(f'val: {len(val_files)} из {len(names)} (val_files.txt)')
    else:
        files = T.list_files(args.train_dir)
        files, _, _ = T.prefilter(files, max_points=20000)
        _, val_files = T.split_by_protein(files, 0.1, 42)
        print(f'val: {len(val_files)} (воспроизведён сплит)')
    if not val_files:
        raise SystemExit('валидационные графы не найдены')

    test_files = None
    if args.test_dir and not args.no_test:
        test_files = T.list_files(args.test_dir)
        print(f'тест: {len(test_files)} графов (лениво, без фильтра)')

    # ── чекпоинты ────────────────────────────────────────────────────
    eps = sorted(glob.glob(os.path.join(args.run_dir, 'ep*.pt')),
                 key=lambda p: int(re.search(r'ep(\d+)',
                                             os.path.basename(p)).group(1)))
    if args.every > 1:
        eps = eps[::args.every]
    if not eps:
        raise SystemExit(f'нет ep*.pt в {args.run_dir}')
    print(f'чекпоинтов: {len(eps)}')

    rows = []
    print()
    hdr = f"{'ckpt':9s} {'val_ROC':>8s} {'val_PR':>8s} {'val_MCC':>8s} {'val_F1':>7s}"
    print(hdr, flush=True)
    for p in eps:
        sd = torch.load(p, map_location='cpu', weights_only=False)
        model = build_model(T, sd, args.layers).to(dev)
        vs, vy = scores_of(model, val_files, T, dev, tag=os.path.basename(p))
        thr = best_threshold(vs, vy)
        mv = metrics_at(vs, vy, thr)
        row = {'ckpt': os.path.basename(p),
               **{'val_' + k: v for k, v in mv.items()}}
        print(f"{row['ckpt']:9s} {mv['roc_auc']:8.4f} {mv['pr_auc']:8.4f} "
              f"{mv['mcc']:8.4f} {mv['f1']:7.4f}", flush=True)
        rows.append(row)
        del model, sd
        if dev.type == 'cuda':
            torch.cuda.empty_cache()

    # ── тест для лучших ──────────────────────────────────────────────
    if test_files:
        ranked = sorted(rows, key=lambda r: -(r['val_pr_auc']
                                              if np.isfinite(r['val_pr_auc']) else -1))
        pick = ranked if args.test_top == 0 else ranked[:args.test_top]
        for row in pick:
            p = os.path.join(args.run_dir, row['ckpt'])
            sd = torch.load(p, map_location='cpu', weights_only=False)
            model = build_model(T, sd, args.layers).to('cpu')  # тест на CPU
            print(f"\nтест для {row['ckpt']} (CPU)...", flush=True)
            ts, ty = scores_of(model, test_files, T, torch.device('cpu'),
                               tag=row['ckpt'])
            mt = metrics_at(ts, ty, row['val_thr'])   # порог с валидации
            row.update({'test_' + k: v for k, v in mt.items()})
            print(f"  test_ROC {mt['roc_auc']:.4f}  test_PR {mt['pr_auc']:.4f}  "
                  f"F1 {mt['f1']:.4f}  MCC {mt['mcc']:.4f}", flush=True)
            del model, sd

    out = args.out or os.path.join(args.run_dir, 'eval_points.csv')
    with open(out, 'w', newline='', encoding='utf-8') as fh:
        fn = list(rows[0].keys())
        for r in rows:
            for k in r:
                if k not in fn:
                    fn.append(k)
        w = csv.DictWriter(fh, fieldnames=fn)
        w.writeheader()
        w.writerows(rows)
    print(f'\nCSV: {out}')

    b_roc = max(rows, key=lambda r: r['val_roc_auc'])
    b_pr = max(rows, key=lambda r: r['val_pr_auc'])
    print(f"лучший val ROC: {b_roc['ckpt']} = {b_roc['val_roc_auc']:.4f}")
    print(f"лучший val PR : {b_pr['ckpt']} = {b_pr['val_pr_auc']:.4f}")
    if 'test_roc_auc' in b_pr:
        print(f"  тест у него: ROC {b_pr['test_roc_auc']:.4f} "
              f"PR {b_pr['test_pr_auc']:.4f}")


if __name__ == '__main__':
    main()
