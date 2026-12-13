#!/usr/bin/env python3
"""
attach_deepppips_labels.py

Для каждого .pt в --graph_dir:
  1. Загружает residue-level labels из deepppips_protein_labels.pkl.
  2. Сопоставляет residue_id (индекс в map) <-> индекс в labels.
  3. Сохраняет:
     - residue_gt [R] — residue-level labels (для агрегации)
     - point_gt   [N] — point-level labels (наследуется от residue)

Сопоставление длин:
  * len(labels) == num_residues — прямое присваивание;
  * --align_shift: если num_residues == len(labels) + 1, ищем позицию вставки
    через difflib.SequenceMatcher по последовательностям:
        seq_struct — последовательность структуры (из .pt, поле 'sequence';
                     fallback: пересчёт по residue_id + --seq_pkl)
        seq_labels — последовательность конструкта набора
                     (--seq_pkl, dset*_sequence_data.pkl)
    Сдвиг применяется только если выравнивание даёт ровно один gap
    и identity >= --min_identity. Иначе белок попадает в failed.
  * иначе — failed с явной причиной.

Отличия от предыдущей версии:
  * Регистронезависимый поиск ключа ('2j3r_A' <-> '2J3R_A').
  * Варианты с подчёркиванием и без ('2WD5_A' <-> '2WD5A').
  * --overwrite: без него существующие файлы пропускаются.
  * --align_shift: допуск на один вставочный остаток.
  * Состояние сдвига пишется в .pt (label_shift) и в _labels_stats.json.

Пример:
    python attach_deepppips_labels.py ^
        --graph_dir ./processed/graphs_new186 ^
        --labels_pkl deepppips_protein_labels.pkl ^
        --out_dir ./processed/graphs_new186_labeled ^
        --seq_pkl X:/chem/DeepPPISP/data_cache/dset186_sequence_data.pkl ^
        --seq_index_map X:/chem/DeepPPISP/data_cache/all_dset_list.pkl ^
        --align_shift --overwrite
"""

import os
import json
import pickle
import glob
import argparse
import difflib

import numpy as np
import torch
from tqdm import tqdm

AA = 'ACDEFGHIKLMNPQRSTVWY'


def build_lookup(protein_to_labels):
    """Регистронезависимый индекс: lower(key) -> реальный ключ."""
    return {str(k).lower(): k for k in protein_to_labels}


def resolve_key(base, protein_to_labels, ci_index):
    """
    Возвращает ключ из protein_to_labels или None.

    Пробует:
      base, base.lower(), base.upper(),
      вариант без '_' (2WD5_A -> 2WD5A) в обоих регистрах,
      вариант с '_' после 4 символов (2WD5A -> 2WD5_A).
    """
    candidates = [base, base.lower(), base.upper()]

    if '_' in base:
        no_us = base.replace('_', '')
        candidates += [no_us, no_us.lower(), no_us.upper()]
    else:
        if len(base) > 4:
            with_us = base[:4] + '_' + base[4:]
            candidates += [with_us, with_us.lower(), with_us.upper()]

    for c in candidates:
        if c in protein_to_labels:
            return c
        low = c.lower()
        if low in ci_index:
            return ci_index[low]
    return None


def load_seq_indexes(seq_pkl, list_pkl):
    """
    Возвращает dict: lower('2j3r_A') -> индекс белка в seq_pkl.
    Берётся из all_dset_list.pkl (поле 4 — id_chain, поле 1 — pdb_idx).
    """
    if not seq_pkl or not list_pkl:
        return {}
    with open(list_pkl, 'rb') as f:
        rows = pickle.load(f)
    idx = {}
    for row in rows:
        name = str(row[4]).lower()
        if name not in idx:
            idx[name] = int(row[1])
    return idx


def decode_seq(seq_pkl, seq_index):
    """Возвращает строку аминокислот для белка seq_index."""
    with open(seq_pkl, 'rb') as f:
        seqs = pickle.load(f)
    if seq_index >= len(seqs):
        return None
    return ''.join(AA[i] for i in seqs[seq_index])


def pdb_chain_seq(pdb_path, chain_id):
    """Последовательность цепи из PDB (только стандартные остатки)."""
    from Bio.PDB import PDBParser, PPBuilder
    st = PDBParser(QUIET=True).get_structure('x', pdb_path)
    model = next(iter(st))
    if chain_id not in model:
        return None
    return ''.join(str(p.get_sequence())
                   for p in PPBuilder().build_peptides(model[chain_id]))


def shifted_mapping(seq_struct, seq_labels, min_identity=0.9):
    """
    Строит маппинг индексов структуры -> индексы labels.

    Допускается ровно одна вставка в seq_struct
    (len(seq_struct) == len(seq_labels) + 1).

    Возвращает (mapping, info) или (None, причина).
    """
    if len(seq_struct) != len(seq_labels) + 1:
        return None, (f'align: len(struct)={len(seq_struct)}, '
                      f'len(labels)={len(seq_labels)}')

    sm = difflib.SequenceMatcher(None, seq_struct, seq_labels, autojunk=False)
    ops = sm.get_opcodes()

    non_equal = [op for op in ops if op[0] != 'equal']
    if len(non_equal) != 1:
        return None, f'align: {len(non_equal)} non-equal blocks'

    tag, i1, i2, j1, j2 = non_equal[0]
    if tag == 'delete' and (i2 - i1) == 1:
        gap_at, gap_len = i1, 1
        gap_aa = seq_struct[i1]
    elif tag == 'insert' and (j2 - j1) == 1:
        gap_at, gap_len = i1, 1
        gap_aa = seq_struct[i1 - 1] if i1 > 0 else '?'
    elif tag == 'replace' and (i2 - i1) == 1 and (j2 - j1) == 0:
        gap_at, gap_len = i1, 1
        gap_aa = seq_struct[i1]
    else:
        return None, f'align: block {tag} {i1}:{i2} vs {j1}:{j2}'

    matches = sum(b.size for b in sm.get_matching_blocks())
    identity = matches / max(1, len(seq_labels))
    if identity < min_identity:
        return None, f'align: identity {identity:.3f} < {min_identity}'

    mapping = np.full(len(seq_struct), -1, dtype=np.int64)
    j = 0
    for i in range(len(seq_struct)):
        if gap_at <= i < gap_at + gap_len:
            continue
        if j >= len(seq_labels):
            break
        mapping[i] = j
        j += 1
    if j != len(seq_labels):
        return None, f'align: mapped {j} of {len(seq_labels)}'

    info = {
        'gap_at': int(gap_at),
        'gap_aa': str(gap_aa),
        'identity': float(identity),
    }
    return mapping, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--graph_dir', required=True)
    ap.add_argument('--labels_pkl', required=True,
                    help='deepppips_protein_labels.pkl')
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--overwrite', action='store_true',
                    help='Перезаписывать уже существующие файлы в out_dir')
    ap.add_argument('--align_shift', action='store_true',
                    help='Допускать один вставочный остаток в структуре')
    ap.add_argument('--seq_pkl', default=None,
                    help='dset*_sequence_data.pkl (списки индексов аминокислот)')
    ap.add_argument('--list_pkl', default=None,
                    help='all_dset_list.pkl (для индекса id_chain -> pdb_idx)')
    ap.add_argument('--min_identity', type=float, default=0.9,
                    help='Минимальная доля совпадений для --align_shift')
    ap.add_argument('--pdb_dir', default=None,
                    help='Каталог с PDB-файлами: структурная последовательность '
                         'для выравнивания берётся из <id>.pdb')
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    with open(args.labels_pkl, 'rb') as f:
        protein_to_labels = pickle.load(f)
    print(f"Loaded labels for {len(protein_to_labels)} proteins")

    ci_index = build_lookup(protein_to_labels)
    seq_index_map = load_seq_indexes(args.seq_pkl, args.list_pkl)
    if args.seq_pkl:
        print(f"Sequence index: {len(seq_index_map)} entries "
              f"(seq_pkl={'да' if args.seq_pkl else 'нет'})")

    graph_paths = sorted(glob.glob(os.path.join(args.graph_dir, '*.pt')))
    print(f"Graphs: {len(graph_paths)}")

    saved = 0
    skipped_existing = 0
    shifted = 0
    failed = []
    stats = []

    for gp in tqdm(graph_paths, desc="Attaching labels"):
        base = os.path.splitext(os.path.basename(gp))[0]
        out_path = os.path.join(args.out_dir, f"{base}.pt")
        if os.path.exists(out_path) and not args.overwrite:
            skipped_existing += 1
            continue

        key = resolve_key(base, protein_to_labels, ci_index)
        if key is None:
            failed.append((base, 'no labels'))
            continue

        labels = np.asarray(protein_to_labels[key])
        try:
            d = torch.load(gp, weights_only=False)
            rid = d['residue_id'].numpy()
            n_res = int(d['num_residues'])
            shift_info = None

            if len(labels) == n_res:
                residue_gt = labels.astype(np.int64)
                point_gt = residue_gt[rid]

            elif args.align_shift and n_res == len(labels) + 1:
                seq_struct = None
                seq_src = None
                if args.pdb_dir:
                    pdb_code = base.split('_')[0]
                    chain = base.split('_')[-1] if '_' in base else 'A'
                    pdb_path = None
                    for cand in (base, base.upper(), base.lower(),
                                 pdb_code, pdb_code.upper(), pdb_code.lower()):
                        p = os.path.join(args.pdb_dir, cand + '.pdb')
                        if os.path.exists(p):
                            pdb_path = p
                            break
                    if pdb_path:
                        try:
                            seq_struct = pdb_chain_seq(pdb_path, chain)
                            seq_src = os.path.basename(pdb_path) + ':' + chain
                        except Exception as e:
                            seq_struct = None
                    if not seq_struct:
                        failed.append((base, f'shift: PDB не прочитан '
                                             f'({pdb_code}, цепь {chain})'))
                        continue
                if not seq_struct and isinstance(d, dict) and 'sequence' in d:
                    seq_struct = str(d['sequence'])
                    seq_src = 'graph.sequence'
                if not seq_struct and args.seq_pkl and base.lower() in seq_index_map:
                    seq_struct = decode_seq(
                        args.seq_pkl, seq_index_map[base.lower()])
                    seq_src = 'seq_pkl'

                seq_labels = None
                if args.seq_pkl and base.lower() in seq_index_map:
                    seq_labels = decode_seq(
                        args.seq_pkl, seq_index_map[base.lower()])

                if not seq_struct or not seq_labels:
                    failed.append((base, 'shift: sequence недоступна '
                                         '(нужны --seq_pkl и --list_pkl, '
                                         'либо поле sequence в .pt)'))
                    continue

                mapping, info = shifted_mapping(
                    seq_struct, seq_labels, args.min_identity)

                if mapping is None:
                    failed.append((base, info))
                    continue

                residue_gt = labels.astype(np.int64)
                point_gt = np.full(len(rid), 0, dtype=np.int64)
                for i, r in enumerate(rid):
                    if 0 <= r < len(mapping):
                        j = mapping[r]
                        if j >= 0:
                            point_gt[i] = labels[j]

                shift_info = info
                shifted += 1
            else:
                failed.append((base, f'len mismatch: labels={len(labels)}, '
                                     f'num_res={n_res}'))
                continue

            d['residue_gt'] = torch.from_numpy(
                np.asarray(residue_gt, dtype=np.int64)).long()
            d['point_gt'] = torch.from_numpy(
                np.asarray(point_gt, dtype=np.int64)).long()
            d['label_key'] = str(key)
            if shift_info is not None:
                d['label_shift'] = json.dumps(shift_info)

            torch.save(d, out_path)
            saved += 1
            entry = {
                'id': base,
                'key': str(key),
                'n_points': int(len(d['pos'])),
                'n_residues': int(n_res),
                'pos_ratio_residue': float(labels.mean()),
                'pos_ratio_point': float(np.asarray(point_gt).mean()),
            }
            if shift_info is not None:
                entry['shift'] = shift_info
            stats.append(entry)
        except Exception as e:
            failed.append((base, str(e)))

    print(f"\n{'='*60}")
    print(f"  ✅ Saved:             {saved}")
    print(f"     из них со сдвигом:  {shifted}")
    print(f"  ⏭️  Skipped existing:  {skipped_existing}")
    print(f"  ❌ Failed:            {len(failed)}")
    print(f"{'='*60}")

    if failed:
        print("\n  First 10 failures:")
        for name, err in failed[:10]:
            print(f"    {name}: {err}")

    if stats:
        with open(os.path.join(args.out_dir, '_labels_stats.json'), 'w') as f:
            json.dump(stats, f, indent=2)

        rr = np.array([s['pos_ratio_residue'] for s in stats])
        pr = np.array([s['pos_ratio_point'] for s in stats])
        print(f"\n  Residue pos_ratio: mean={rr.mean():.3f}, "
              f"median={np.median(rr):.3f}")
        print(f"  Point   pos_ratio: mean={pr.mean():.3f}, "
              f"median={np.median(pr):.3f}")


if __name__ == '__main__':
    main()
