#!/usr/bin/env python3
"""
label_dsasa_points.py  —  разметка интерфейса по процедуре MaSIF / dMaSIF

По статье MaSIF (Gainza et al., Nat. Methods 2019), Methods,
«Definition of interface points in a protein surface»:

    Ground truth — область поверхности, которая становится недоступной
    растворителю при образовании комплекса. Вычисляются поверхности
    комплекса и свободных партнёров. Области поверхности свободного
    партнёра, у которых НЕТ СООТВЕТСТВУЮЩЕЙ ПОВЕРХНОСТИ в связанном
    комплексе, определяются как интерфейс.

Значит разметка ставится НЕ по атомам и НЕ по разности SASA атомных сфер,
а по точкам поверхности:

    1. Берём точки SES свободного рецептора (готовы в .pt: pos, x, norms).
    2. Строим SES комплекса (рецептор + все партнёрские цепи) тем же
       аналитическим сэмплером.
    3. Для каждой точки свободной поверхности ищем ближайшую точку
       поверхности комплекса.
    4. Точка интерфейсна, если у неё НЕТ соответствия: либо ближайшая
       точка дальше допуска (--match_tol), либо ближайшая оказалась
       «внутри» (её нормаль смотрит в другую сторону), и т.п.

Точки комплекса и свободной структуры НЕ совпадают поэлементно —
сэмплеры разные, состав атомов разный, поверхность комплекса «срезает»
часть свободной. Поэтому соответствие ищется с допуском по расстоянию.

Ключевой параметр — --match_tol: максимальное расстояние, при котором
точка свободной поверхности считается «ещё существующей» в комплексе.
Обоснование значения: шаг сетки точек (POINT_AREA = 1 Å² даёт шаг
порядка 1 Å). Точка свободной поверхности, которая осталась на месте,
в комплексе имеет соседа не дальше ~шага сетки; если её накрыл партнёр,
ближайшая точка комплекса окажется существенно дальше или её не будет.

Режимы:
  --points_dir  каталог с .pt от preprocess_single_chain_v2.py
  --out_dir     куда класть размеченные .pt (поле point_gt)
  --match_tol   допуск соответствия, Å (по умолчанию 1.0)
  --compare_ply сверка с разметкой .ply dMaSIF (iface)
  --overwrite

Пример:
    python label_dsasa_points.py --points_dir ./processed/raw_dmasif_test ^
        --pdb_dir X:/chem/datasets/raw --out_dir ./processed/labeled_test ^
        --match_tol 1.0 --compare_ply --ply_dir X:/chem/01-benchmark_surfaces ^
        --overwrite --report_json rep.json
"""

import os
import glob
import json
import argparse

import numpy as np
import torch

from Bio.PDB import PDBParser
from scipy.spatial import cKDTree

PROBE_RADIUS = 1.4
POINT_AREA = 1.0
VDW_RADII = {'C': 1.70, 'N': 1.55, 'O': 1.52, 'S': 1.80, 'P': 1.80, 'H': 1.20}


# ─────────────────────────────────────────────────────────────────────────────
# PDB
# ─────────────────────────────────────────────────────────────────────────────
def _iter_pdb_atom_lines(pdb_path):
    """Строки ATOM первой модели. Устойчиво к битым записям."""
    with open(pdb_path, 'r', errors='replace') as fh:
        for line in fh:
            rec = line[:6]
            if rec == 'ENDMDL':
                break
            if rec == 'ATOM  ':
                yield line.rstrip('\r\n')


def _parse_elem(line, atom_name):
    """Элемент из колонок 77-78, иначе эвристика по имени атома."""
    elem = line[76:78].strip().upper()
    if elem in VDW_RADII:
        return elem
    nm = atom_name.strip().upper()
    if not nm:
        return 'C'
    stripped = nm.lstrip('0123456789')
    first = stripped[0] if stripped else 'C'
    return first if first in VDW_RADII else 'C'


def load_atoms_np(pdb_path, chain_ids):
    """
    Тяжёлые атомы цепей. Ручной разбор вместо Bio.PDB.PDBParser:
    строки с битой/отсутствующей координатой пропускаются, а не валят
    весь файл (3EUH: 'Invalid or missing coordinate(s) at line 12339').
    Гетеро-записи (HETATM: лиганды, ионы, добавленные пептиды) не берутся
    — как и в прежнем варианте с проверкой id[0] != ' '.
    """
    target = set(chain_ids)
    coords, radii = [], []
    for line in _iter_pdb_atom_lines(pdb_path):
        if line[21:22] not in target:
            continue
        atom_name = line[12:16]
        try:
            x = float(line[30:38])
            y = float(line[38:46])
            z = float(line[46:54])
        except ValueError:
            continue
        elem = _parse_elem(line, atom_name)
        if elem == 'H':
            continue
        coords.append([x, y, z])
        radii.append(VDW_RADII.get(elem, 1.70))
    if not coords:
        raise RuntimeError(f'нет тяжёлых атомов: {chain_ids}')
    return np.asarray(coords, dtype=np.float64), np.asarray(radii)


def all_chain_ids(pdb_path):
    """Цепи из записей ATOM первой модели, в порядке появления."""
    seen = []
    for line in _iter_pdb_atom_lines(pdb_path):
        c = line[21:22]
        if c and c != ' ' and c not in seen:
            seen.append(c)
    return seen


# ─────────────────────────────────────────────────────────────────────────────
# SES через аналитический сэмплер проекта (тот же, что дал pos в .pt)
# ─────────────────────────────────────────────────────────────────────────────
def build_ses(coords, radii, device):
    from ses.analytic import _sample_analytic_samples
    t_c = torch.as_tensor(coords, dtype=torch.float32, device=device)
    t_r = torch.as_tensor(radii, dtype=torch.float32, device=device)
    s = _sample_analytic_samples(
        t_c, t_r, probe_radius=PROBE_RADIUS, point_area=POINT_AREA,
        include_normals=True, include_atom_weights=False,
        atom_filter_samples=256, pair_filter_samples=24,
        max_probe_triples=3_000_000)
    pts = s.points.detach().cpu().numpy().astype(np.float64)
    nrm = None
    if s.normals is not None:
        nrm = s.normals.detach().cpu().numpy().astype(np.float64)
    return pts, nrm


def unit(v):
    n = np.linalg.norm(v, axis=1, keepdims=True)
    return v / np.clip(n, 1e-12, None)


# ─────────────────────────────────────────────────────────────────────────────
# РАЗМЕТКА
# ─────────────────────────────────────────────────────────────────────────────
def label_free_points(free_pts, free_nrm, compl_pts, compl_nrm,
                      match_tol=1.0, normal_tol=0.0, chunk=4096):
    """
    Точка свободной поверхности интерфейсна, если в комплексе у неё
    НЕТ соответствующей поверхности.

    Соответствие: ближайшая точка комплекса в пределах match_tol,
    у которой нормаль согласована (скалярное произведение нормалей
    >= normal_tol; по умолчанию 0 — не противоположные).

    Возвращает:
        y [N] int64   (1 = интерфейс)
        d [N] float64 (расстояние до ближайшей точки комплекса)
    """
    tree = cKDTree(compl_pts)
    N = free_pts.shape[0]
    y = np.zeros(N, dtype=np.int64)
    dmin = np.full(N, np.inf, dtype=np.float64)

    q_nrm = unit(free_nrm) if free_nrm is not None else None
    c_nrm = unit(compl_nrm) if compl_nrm is not None else None

    for s in range(0, N, chunk):
        e = min(s + chunk, N)
        # ищем несколько кандидатов, чтобы учесть согласованность нормалей
        k = 4 if (q_nrm is not None and c_nrm is not None) else 1
        d, j = tree.query(free_pts[s:e], k=k)
        if k == 1:
            d = d[:, None]
            j = j[:, None]

        ok = np.zeros(e - s, dtype=bool)
        best = np.full(e - s, np.inf)
        for col in range(k):
            dcol, jcol = d[:, col], j[:, col]
            fine = np.isfinite(dcol) & (dcol <= match_tol)
            if q_nrm is not None and c_nrm is not None:
                cosang = (q_nrm[s:e] * c_nrm[jcol]).sum(axis=1)
                fine &= (cosang >= normal_tol)
            better = fine & (dcol < best)
            best = np.where(better, dcol, best)
            ok |= fine

        dmin[s:e] = best if ok.any() else d[:, 0]
        y[s:e] = (~ok).astype(np.int64)

    return y, dmin


# ─────────────────────────────────────────────────────────────────────────────
# .ply dMaSIF
# ─────────────────────────────────────────────────────────────────────────────
def read_ply(path):
    with open(path, 'rb') as f:
        header = []
        while True:
            ln = f.readline()
            if not ln:
                raise RuntimeError(f'{path}: нет end_header')
            s = ln.decode('ascii', errors='replace').strip()
            header.append(s)
            if s == 'end_header':
                break

        fmt, n_vert, props, in_v = None, 0, [], False
        for s in header:
            if s.startswith('format '):
                fmt = s.split()[1]
            elif s.startswith('element '):
                p = s.split()
                in_v = (p[1] == 'vertex')
                if in_v:
                    n_vert = int(p[2])
            elif s.startswith('property ') and in_v:
                p = s.split()
                props.append((p[-1], p[1]))

        names = [p[0] for p in props]
        for need in ('x', 'y', 'z'):
            if need not in names:
                raise RuntimeError(f'{path}: нет {need}')

        lab = None
        for c in ('iface', 'gt', 'label', 'labels', 'scalar_field',
                  'interface', 'mask', 'y'):
            if c in names:
                lab = c
                break

        dt = {'float': '<f4', 'float32': '<f4', 'double': '<f8',
              'float64': '<f8', 'char': 'i1', 'uchar': 'u1',
              'short': '<i2', 'ushort': '<u2', 'int': '<i4', 'uint': '<u4'}
        dtypes = [(nm, dt[tp]) for nm, tp in props]

        if fmt == 'ascii':
            arr = np.zeros(n_vert, dtype=dtypes)
            data = np.loadtxt(f, max_rows=n_vert, ndmin=2)
            for k, (nm, _) in enumerate(props):
                arr[nm] = data[:, k]
        elif fmt == 'binary_little_endian':
            arr = np.frombuffer(f.read(n_vert * np.dtype(dtypes).itemsize),
                                dtype=dtypes, count=n_vert)
        else:
            raise RuntimeError(f'{path}: формат {fmt}')

    pts = np.stack([arr['x'], arr['y'], arr['z']], axis=1).astype(np.float64)
    labels = arr[lab].astype(np.float64) if lab else None
    if labels is not None:
        labels = (labels > 0.5).astype(np.int64)
    return pts, labels


def compare(points, our, ply_pts, ply_lab, radius=0.5):
    if ply_lab is None:
        return None
    tree = cKDTree(ply_pts)
    d, j = tree.query(points, k=1)
    within = d <= radius
    n = int(within.sum())
    if n == 0:
        return {'matched': 0, 'radius': radius}

    o = our[within].astype(np.int64)
    t = ply_lab[j[within]].astype(np.int64)
    tp = int(((o == 1) & (t == 1)).sum())
    fp = int(((o == 1) & (t == 0)).sum())
    fn = int(((o == 0) & (t == 1)).sum())
    tn = int(((o == 0) & (t == 0)).sum())

    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    iou = tp / (tp + fp + fn) if (tp + fp + fn) else 0.0

    return {'matched': n, 'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn,
            'precision': prec, 'recall': rec, 'f1': f1, 'iou': iou,
            'pos_ours': float(o.mean()), 'pos_ply': float(t.mean()),
            'agree_frac': (tp + tn) / n,
            'baseline_all_zero': (tn + fn) / n,
            'dist_median': float(np.median(d[within])), 'radius': radius}


# ─────────────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--points_dir', required=True)
    ap.add_argument('--pdb_dir', required=True)
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--match_tol', type=float, default=1.0,
                    help='Допуск соответствия точки свободной поверхности '
                         'точке комплекса, Å')
    ap.add_argument('--normal_tol', type=float, default=0.0,
                    help='Минимальный косинус между нормалями при '
                         'сопоставлении (0 = не противоположные)')
    ap.add_argument('--limit', type=int, default=None)
    ap.add_argument('--overwrite', action='store_true')
    ap.add_argument('--compare_ply', action='store_true')
    ap.add_argument('--ply_dir', default=None)
    ap.add_argument('--ply_radius', type=float, default=0.5)
    ap.add_argument('--report_json', default='label_report.json')
    ap.add_argument('--cpu', action='store_true')
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device('cpu' if args.cpu or not torch.cuda.is_available()
                          else 'cuda')

    files = sorted(glob.glob(os.path.join(args.points_dir, '*.pt')))
    if args.limit:
        files = files[:args.limit]
    print(f'графов: {len(files)}  match_tol={args.match_tol} Å  '
          f'normal_tol={args.normal_tol}')

    report, done, failed = [], 0, []
    for f in files:
        base = os.path.splitext(os.path.basename(f))[0]
        out_path = os.path.join(args.out_dir, base + '.pt')
        if os.path.exists(out_path) and not args.overwrite:
            continue
        try:
            d = torch.load(f, weights_only=False)
            pdb_id = str(d['pdb_id'])
            code = pdb_id.split('_')[0]
            rec = list(d['receptor_chains'])

            pdb_path = None
            for c in (code.upper() + '.pdb', code + '.pdb', code.lower() + '.pdb'):
                p = os.path.join(args.pdb_dir, c)
                if os.path.exists(p):
                    pdb_path = p
                    break
            if pdb_path is None:
                raise FileNotFoundError(f'{code}.pdb')

            lig = [c for c in all_chain_ids(pdb_path) if c not in set(rec)]
            if not lig:
                raise RuntimeError('нет партнёрских цепей')

            free_pts = d['pos'].numpy().astype(np.float64)
            free_nrm = (d['norms'].numpy().astype(np.float64)
                        if 'norms' in d else None)

            # SES комплекса: рецептор + все партнёры
            c_all, r_all = load_atoms_np(pdb_path, rec + lig)
            compl_pts, compl_nrm = build_ses(c_all, r_all, device)

            y, dmin = label_free_points(
                free_pts, free_nrm, compl_pts, compl_nrm,
                match_tol=args.match_tol, normal_tol=args.normal_tol)

            out = dict(d)
            out['point_gt'] = torch.from_numpy(y).long()
            out['match_tol'] = float(args.match_tol)
            out['label_rule'] = 'masif_no_corresponding_surface'

            entry = {'id': base, 'points': int(len(y)),
                     'iface_frac': float(y.mean()),
                     'compl_points': int(len(compl_pts)),
                     'dist_median': float(np.median(dmin)),
                     'dist_p90': float(np.percentile(dmin, 90))}

            if args.compare_ply and args.ply_dir:
                ply = os.path.join(args.ply_dir, f'{code.upper()}_{"".join(rec)}.ply')
                if not os.path.exists(ply):
                    hits = glob.glob(os.path.join(
                        args.ply_dir, f'*{code.upper()}*{rec[0]}*.ply'))
                    ply = hits[0] if hits else None
                if ply:
                    try:
                        pp, pl = read_ply(ply)
                        entry['ply'] = compare(free_pts, y, pp, pl,
                                               args.ply_radius)
                    except Exception as e:
                        entry['ply'] = {'error': str(e)}

            torch.save(out, out_path)
            report.append(entry)
            done += 1
            print(f'  ✅ {base}: iface {y.mean():.3f}  '
                  f'd_med {np.median(dmin):.2f} Å')
        except Exception as e:
            failed.append((base, str(e)))
            print(f'  ❌ {base}: {e}')

    print(f'\nготово: {done}, ошибок: {len(failed)}')
    for b, e in failed[:10]:
        print(f'   {b}: {e}')

    if report:
        fr = np.array([r['iface_frac'] for r in report])
        print(f'доля интерфейсных точек: медиана {np.median(fr):.3f}, '
              f'min {fr.min():.3f}, max {fr.max():.3f}')
        plies = [r['ply'] for r in report
                 if isinstance(r.get('ply'), dict) and r['ply'].get('matched')]
        if plies:
            for key in ('precision', 'recall', 'f1', 'iou'):
                v = np.array([p[key] for p in plies])
                print(f'  {key}: медиана {np.median(v):.3f}')
            print(f'  n сверенных: {len(plies)}')

    with open(args.report_json, 'w', encoding='utf-8') as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)
    print(f'💾 {args.report_json}')


if __name__ == '__main__':
    main()
