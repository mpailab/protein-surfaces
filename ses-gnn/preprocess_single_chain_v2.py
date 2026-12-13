#!/usr/bin/env python3
"""
preprocess_single_chain.py

Построение SES-поверхности для ОДИНОЧНОЙ цепи (или нескольких цепей,
рассматриваемых как единый рецептор, например 'BG').

Используется для задачи binding site identification (как в dMaSIF):
на вход подаётся одна цепь, партнёр на этапе инференса неизвестен.

Формат входного списка (по одной строке):
    1EZ1_B
    1F06_A
    1GP2_BG     # гетеродимер B+G как единый рецептор
    ...

Отличие от preprocess.py:
  - Вход: PDBID_CHAIN (без второго партнёра)
  - y НЕ вычисляется (ставится 0). Метрики считаются по разметке dMaSIF
    через матчинг точек (см. evaluate_on_dmasif.py).
  - Формат сохранения совместим с build_graphs.py и evaluate_on_dmasif.py.

Пример:
    python preprocess_single_chain.py \
        --list testing.txt \
        --pdb_dir ./pdb_files \
        --out_dir ./processed/raw_test_single
"""

import os
import sys
import gc
import time
import argparse
import traceback
import numpy as np
import torch
import torch.nn.functional as F
from Bio.PDB import PDBParser
from tqdm import tqdm


# ─────────────────────────────────────────────────────────────────────────────
# CONFIG (идентично preprocess.py)
# ─────────────────────────────────────────────────────────────────────────────
VDW_RADII = {'C': 1.70, 'N': 1.55, 'O': 1.52, 'S': 1.80, 'P': 1.80, 'H': 1.20}
PROBE_RADIUS = 1.4
POINT_AREA = 1.0   # константа протокола: во всех экспериментах 1.0
ATOM_FILTER_SAMPLES = 256
PAIR_FILTER_SAMPLES = 24
MAX_PROBE_TRIPLES = 3_000_000

ELE2NUM = {"C": 0, "O": 1, "N": 2, "S": 3, "SE": 4}
NUM_ELEM_TYPES = 5   # H не входит: водороды не тяжёлые и не участвуют


# Остаточные химические признаки: гидрофобность Kyte-Doolittle (нормированная
# на 4.5) и заряд боковой цепи при pH 7. Считаются по типу остатка, а не по
# составу опорных атомов, поэтому от дискретизации поверхности не зависят.
KD = {
    "ALA": 1.8, "ARG": -4.5, "ASN": -3.5, "ASP": -3.5, "CYS": 2.5,
    "GLN": -3.5, "GLU": -3.5, "GLY": -0.4, "HIS": -3.2, "ILE": 4.5,
    "LEU": 3.8, "LYS": -3.9, "MET": 1.9, "PHE": 2.8, "PRO": -1.6,
    "SER": -0.8, "THR": -0.7, "TRP": -0.9, "TYR": -1.3, "VAL": 4.2,
}
CHARGE = {"ASP": -1.0, "GLU": -1.0, "LYS": 1.0, "ARG": 1.0}
KD_SCALE = 4.5


def residue_feature_table(names, dtype=torch.float32, device="cpu"):
    """Тензор (num_residues, 2): KD/4.5 и заряд остатка."""
    t = torch.zeros((len(names), 2), dtype=dtype, device=device)
    for i, nm in enumerate(names):
        t[i, 0] = KD.get(nm, 0.0) / KD_SCALE
        t[i, 1] = CHARGE.get(nm, 0.0)
    return t


# ─────────────────────────────────────────────────────────────────────────────
# UTILITIES (идентично preprocess.py)
# ─────────────────────────────────────────────────────────────────────────────
def _iter_pdb_atom_lines(pdb_path):
    """
    Строки ATOM/HETATM первой модели. Устойчиво к битым записям.

    Возвращает (запись, строка). HETATM сохраняются: Bio.PDB PDBParser
    тоже их читает, а отбор по типу остатка (вода, лиганд, полимер)
    делается выше, как и раньше.
    """
    with open(pdb_path, "r", errors="replace") as fh:
        for line in fh:
            rec = line[:6]
            if rec == "ENDMDL":
                break
            if rec == "ATOM  " or rec == "HETATM":
                yield rec, line.rstrip("\r\n")


def _parse_elem(line, atom_name):
    """Элемент из колонок 77-78, иначе эвристика по имени атома."""
    elem = line[76:78].strip().upper()
    if elem in VDW_RADII or elem in ELE2NUM:
        return elem
    nm = atom_name.strip().upper()
    if not nm:
        return "C"
    if nm[:2] == "SE":
        return "Se"
    stripped = nm.lstrip("0123456789")
    first = stripped[0] if stripped else "C"
    return first if first in VDW_RADII else "C"


def load_chain_coords_with_elements(pdb_path, chain_ids):
    """
    Загружает тяжёлые атомы указанных цепей с элементами (модель 1).

    Разбор ручной, без Bio.PDB.PDBParser: строки с битой или
    отсутствующей координатой пропускаются, а не валят весь файл
    (на серверной копии 3EUH строгий парсер падал на line 12339).
    """
    target_chains = set(chain_ids)
    coords, radii, elem_onehot = [], [], []
    res_names = {}
    atom_res_key = []
    skipped = 0

    for rec, line in _iter_pdb_atom_lines(pdb_path):
        chain_id = line[21:22]
        if chain_id not in target_chains:
            continue
        # Прежнее поведение: в разбор идут только полимерные остатки
        # цепи (ATOM, hetero-флаг ' '). HETATM-записи (лиганды, ионы,
        # нестандартные остатки, добавленные пептиды 441-451) не берём.
        if rec == "HETATM":
            continue
        atom_name = line[12:16]
        try:
            x = float(line[30:38])
            y = float(line[38:46])
            z = float(line[46:54])
        except ValueError:
            skipped += 1
            continue
        elem = _parse_elem(line, atom_name)
        if elem == "H":
            continue
        try:
            res_seq_i = int(line[22:26].strip())
        except ValueError:
            skipped += 1
            continue
        icode = line[26:27].strip()

        coords.append((x, y, z))
        radii.append(VDW_RADII.get(elem, 1.70))
        vec = torch.zeros(NUM_ELEM_TYPES, dtype=torch.float32)
        vec[ELE2NUM.get(elem, 0)] = 1.0
        elem_onehot.append(vec)
        key = (chain_id, res_seq_i, icode)
        atom_res_key.append(key)
        res_names.setdefault(key, line[17:20].strip().upper())

    if not coords:
        raise RuntimeError("No heavy atoms in chains %s" % (chain_ids,))
    if skipped:
        print("  [warn] %s: пропущено битых строк %d"
              % (os.path.basename(pdb_path), skipped))

    coords = torch.tensor(np.array(coords, dtype=np.float32))
    radii = torch.tensor(np.array(radii, dtype=np.float32))
    elem_onehot = torch.stack(elem_onehot)

    residue_id_map = {}
    atom_res_idx = []
    residue_names = []
    for key in atom_res_key:
        if key not in residue_id_map:
            residue_id_map[key] = len(residue_id_map)
            residue_names.append(res_names.get(key, 'UNK'))
        atom_res_idx.append(residue_id_map[key])

    return coords, radii, elem_onehot, atom_res_idx, residue_id_map, residue_names


# ─────────────────────────────────────────────────────────────────────────────
# SES SURFACE BUILDING (идентично preprocess.py)
# ─────────────────────────────────────────────────────────────────────────────
def _nearest_atom(coords, pts, missing, chunk=1024):
    """
    Ближайший атом рецептора для точек, у которых нет опорного атома.
    coords [M,3] на device; pts [N,3]; missing — индексы точек.
    Возвращает [len(missing)] long с индексами атомов.
    """
    out = torch.empty(len(missing), dtype=torch.long, device=coords.device)
    for s in range(0, len(missing), chunk):
        e = min(s + chunk, len(missing))
        q = pts[missing[s:e]]
        d = torch.cdist(q, coords)
        out[s:e] = d.argmin(dim=1)
    return out


def build_ses_surface(coords, radii, elements, device, atom_res_idx=None,
                      residue_names=None, point_area=None):
    """Строит SES-поверхность; возвращает pts, norms, x (13-D) и residue_id точек.

    point_area — площадь на точку (Å²). Меньше значение -> плотнее сетка.
    Нужен для отдельных цепей, у которых после отбрасывания HETATM
    поверхность становится слишком редкой и степень вершины падает ниже
    порога проверки графа.
    """
    from ses.analytic import _sample_analytic_samples

    samples = _sample_analytic_samples(
        coords, radii,
        probe_radius=PROBE_RADIUS,
        point_area=(POINT_AREA if point_area is None else point_area),
        include_normals=True,
        include_atom_weights=False,
        atom_filter_samples=ATOM_FILTER_SAMPLES,
        pair_filter_samples=PAIR_FILTER_SAMPLES,
        max_probe_triples=MAX_PROBE_TRIPLES,
    )

    pts = samples.points
    norms = samples.normals
    block_types = samples.block_types

    if pts.numel() == 0:
        raise ValueError("SES sampling failed")
    if norms is None:
        norms = torch.zeros_like(pts)

    patch_onehot = F.one_hot((block_types - 1).clamp(0, 2), num_classes=3).float()

    support_idx = samples.support_indices.clamp_min(0)
    support_mask = samples.support_mask
    elem_per_support = elements[support_idx] * support_mask.unsqueeze(-1)
    elem_multihot = elem_per_support.sum(dim=1).clamp(0.0, 1.0)

    residue_id = None
    if atom_res_idx is not None:
        atom_res = torch.as_tensor(atom_res_idx, dtype=torch.long).to(device)
        idx = support_idx.to(device).long()                 # [N, K] индексы опорных атомов
        mask = support_mask.to(device).bool()               # [N, K]
        res = atom_res[idx]                                 # [N, K] остатки опорных атомов
        res = torch.where(mask, res, torch.full_like(res, -1))
        has = (res >= 0).any(dim=1)                         # у точки есть валидный опорный атом
        first = (res >= 0).float().argmax(dim=1)            # первый валидный
        picked = res.gather(1, first.unsqueeze(1)).squeeze(1)
        residue_id = torch.where(has, picked, torch.zeros_like(picked)).cpu()

        # индекс опорного атома: первый валидный поддерживающий атом
        picked_atom = idx.gather(1, first.unsqueeze(1)).squeeze(1)
        support_atom = torch.where(
            has, picked_atom, torch.full_like(picked_atom, -1)).cpu()
        support_is_nearest = (~has).cpu()

        # fallback: для точек без опоры — ближайший атом рецептора
        if (~has).any():
            missing = torch.nonzero(~has, as_tuple=False).squeeze(1)
            nearest = _nearest_atom(coords, pts, missing)
            support_atom[missing.cpu()] = nearest.cpu()

    # химические признаки — по остатку точки, а не по опорным атомам
    if residue_id is not None and residue_names:
        feat = residue_feature_table(residue_names, dtype=elements.dtype,
                                     device=device)
        chem_props = feat[residue_id.to(device)]
    else:
        chem_props = torch.zeros((pts.shape[0], 2), dtype=elements.dtype,
                                 device=device)

    x = torch.cat([norms, patch_onehot, elem_multihot, chem_props], dim=-1)

    return pts, norms, x, residue_id, support_atom, support_is_nearest


# ─────────────────────────────────────────────────────────────────────────────
# PARSING
# ─────────────────────────────────────────────────────────────────────────────
def parse_single_chain_entry(line):
    """
    '1acb_I'   -> ('1acb', 'I')
    '2WD5A'    -> ('2WD5', 'A')     # DeepPPIPS dset164
    '1k5d_AB'  -> ('1k5d', 'AB')
    """
    line = line.strip()
    if '_' in line:
        parts = line.split('_', 1)
        return parts[0], parts[1]
    else:
        # Формат PDB_CHAIN без '_', например 2WD5A
        return line[:4], line[4:]

# ─────────────────────────────────────────────────────────────────────────────
# PROCESS ONE ENTRY
# ─────────────────────────────────────────────────────────────────────────────
def process_one(pdb_id: str, chain_str: str, pdb_dir: str, out_dir: str,
                force_cpu: bool = False, point_area: float = None):
    pdb_path = None
    for candidate in [f"{pdb_id}.pdb",
                      f"{pdb_id.upper()}.pdb",
                      f"{pdb_id.lower()}.pdb"]:
        cand = os.path.join(pdb_dir, candidate)
        if os.path.isfile(cand):
            pdb_path = cand
            break
    if pdb_path is None:
        raise FileNotFoundError(f"Missing PDB: {pdb_dir}/{pdb_id}.pdb")

    if force_cpu:
        device = torch.device('cpu')
    else:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 'BG' -> ['B','G'], 'B' -> ['B']
    chain_list = list(chain_str)

    (coords, radii, elems, atom_res_idx, residue_id_map,
     residue_names) = load_chain_coords_with_elements(pdb_path, chain_list)
    coords = coords.to(device)
    radii = radii.to(device)
    elems = elems.to(device)

    pts, norms, x, residue_id, support_atom, support_is_nearest = build_ses_surface(
        coords, radii, elems, device, atom_res_idx=atom_res_idx,
        residue_names=residue_names, point_area=point_area)

    # y — placeholder. Для инференса не используется.
    # Метрики считаются по разметке dMaSIF через матчинг точек.
    y = torch.zeros(len(pts), dtype=torch.float32)

    # Привязка точек к остаткам: residue_id_map[(chain, resseq, icode)] -> индекс
    inv_map = {v: k for k, v in residue_id_map.items()}
    num_residues = len(residue_id_map)

    data = {
        'pos': pts.cpu(),
        'x': x.cpu(),
        'norms': norms.cpu(),
        'y': y,
        'pdb_id': f"{pdb_id}_{chain_str}",
        'mode': 'ppi',                          # для консистентности с preprocess.py
        'receptor_chains': chain_list,          # ['B'] или ['B','G']
        'ligand_chains': [],                    # партнёра нет
        'num_points': int(len(pts)),
        'residue_id': residue_id if residue_id is not None else torch.zeros(len(pts), dtype=torch.long),
        'num_residues': int(num_residues),
        'residue_id_map': {i: inv_map[i] for i in range(num_residues)},
        # индекс опорного атома в порядке тяжёлых атомов рецептора
        # (том же порядке, что в load_chain_coords_with_elements и compute_delta_sasa)
        'atom_id': support_atom.long(),
        'atom_is_nearest': support_is_nearest.bool(),
    }

    out_name = f"{pdb_id}_{chain_str}.pt"
    torch.save(data, os.path.join(out_dir, out_name))
    return out_name


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def preprocess(list_file: str, pdb_dir: str, out_dir: str, force_cpu: bool = False,
               point_area: float = None):
    os.makedirs(pdb_dir, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)

    with open(list_file, 'r') as f:
        entries = [ln.strip() for ln in f if ln.strip()]

    print(f"📋 Загружено {len(entries)} записей из {list_file}")

    saved, skipped, failed = 0, 0, 0
    failed_details = []
    total_start = time.time()

    for line in tqdm(entries, desc="Preprocessing"):
        try:
            pdb_id, chain_str = parse_single_chain_entry(line)
        except Exception as e:
            failed += 1
            failed_details.append((line, f"parse: {e}"))
            tqdm.write(f"❌ {line}: parse error: {e}")
            continue

        # Ищем PDB в разных регистрах
        pdb_path = None
        for candidate in [f"{pdb_id}.pdb",
                          f"{pdb_id.upper()}.pdb",
                          f"{pdb_id.lower()}.pdb"]:
            cand = os.path.join(pdb_dir, candidate)
            if os.path.isfile(cand):
                pdb_path = cand
                break

        if pdb_path is None:
            skipped += 1
            tqdm.write(f"⚠️  {line}: missing PDB file {pdb_dir}/{pdb_id}.pdb")
            continue

        try:
            process_one(pdb_id, chain_str, pdb_dir, out_dir, force_cpu=force_cpu,
                        point_area=point_area)
            saved += 1
        except Exception as e:
            failed += 1
            failed_details.append((line, str(e)))
            tqdm.write(f"❌ {line} FAILED: {e}")
            traceback.print_exc(file=sys.stderr)
        finally:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    total_elapsed = time.time() - total_start
    print(f"\n{'='*60}")
    print(f"📊 ПРЕПРОЦЕССИНГ ЗАВЕРШЁН")
    print(f"{'='*60}")
    print(f"  Сохранено:   {saved}")
    print(f"  Пропущено:   {skipped}")
    print(f"  Ошибок:      {failed}")
    print(f"  Время:       {total_elapsed:.1f} сек")
    print(f"  Выходная папка: {out_dir}")

    if failed_details:
        print(f"\n  Первые 10 ошибок:")
        for name, why in failed_details[:10]:
            print(f"     {name}: {why}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--list', type=str, required=True,
                        help='Список PDBID_CHAIN (по одному на строку)')
    parser.add_argument('--pdb_dir', type=str, default='./pdb_files')
    parser.add_argument('--out_dir', type=str, default='./processed/raw_single')
    parser.add_argument('--point_area', type=float, default=None,
                        help='Площадь на точку SES в Å² (по умолчанию 1.0). '
                             'Меньше — плотнее сетка; нужно для отдельных '
                             'цепей, у которых поверхность слишком редкая')
    parser.add_argument('--cpu', action='store_true',
                        help='Принудительно использовать CPU (медленнее, но без OOM)')
    args = parser.parse_args()

    preprocess(args.list, args.pdb_dir, args.out_dir, force_cpu=args.cpu,
               point_area=args.point_area)


if __name__ == '__main__':
    main()