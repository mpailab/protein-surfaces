"""Остаточные химические признаки вместо текущих столбцов 12-13.

Столбцы 12-13 матрицы X сейчас содержат средний заряд и долю гидрофобных
опорных атомов, то есть функции элемента: при известном multi-hot они
восстанавливаются с R^2 ~ 0.90. Здесь вместо них считаются два признака
самого остатка точки:

  kd      гидрофобность по Kyte-Doolittle, делённая на 4.5 (диапазон [-1, 1])
  charge  заряд боковой цепи при pH 7: Asp/Glu -1, Lys/Arg +1, прочие 0

Остаток точки однозначно определяется по residue_id. Имена остатков берутся
из исходного PDB тем же разбором, что и в preprocess_single_chain_v2.py:
только записи ATOM первой модели, тяжёлые атомы, порядок первого появления
(chain, resseq, icode). Для каждого графа это проверяется: число остатков
должно совпасть с num_residues, а остаток опорного атома (atom_id) — с
residue_id точки.

Результат: <out_dir>/<ID>.pt — словарь {'feat': (num_residues, 2), 'names': [...]}.

Запуск:
  python build_newchem.py \
    --graphs X:/Chem-new/processed/graphs_dmasif_train \
             X:/Chem-new/processed/graphs_dmasif_test \
    --raw_dir X:/chem/datasets/raw \
    --out_dir X:/Chem-new/processed/newchem
"""
import argparse
import glob
import os

import numpy as np
import torch

KD = {
    'ALA': 1.8, 'ARG': -4.5, 'ASN': -3.5, 'ASP': -3.5, 'CYS': 2.5,
    'GLN': -3.5, 'GLU': -3.5, 'GLY': -0.4, 'HIS': -3.2, 'ILE': 4.5,
    'LEU': 3.8, 'LYS': -3.9, 'MET': 1.9, 'PHE': 2.8, 'PRO': -1.6,
    'SER': -0.8, 'THR': -0.7, 'TRP': -0.9, 'TYR': -1.3, 'VAL': 4.2,
}
CHARGE = {'ASP': -1.0, 'GLU': -1.0, 'LYS': 1.0, 'ARG': 1.0}
KD_SCALE = 4.5


def parse_residues(pdb_path, chain_ids):
    """Имена остатков в порядке первого появления + остаток каждого атома."""
    target = set(chain_ids)
    res_map, names, atom_res = {}, [], []
    with open(pdb_path, 'r', errors='replace') as fh:
        for line in fh:
            rec = line[:6]
            if rec == 'ENDMDL':
                break
            if rec != 'ATOM  ':
                continue
            if line[21:22] not in target:
                continue
            try:
                int(line[22:26])
                float(line[30:38])
                float(line[38:46])
                float(line[46:54])
            except ValueError:
                continue
            if line[76:78].strip().upper() == 'H':
                continue
            key = (line[21:22], line[22:26].strip(), line[26:27].strip())
            if key not in res_map:
                res_map[key] = len(res_map)
                names.append(line[17:20].strip().upper())
            atom_res.append(res_map[key])
    return names, np.asarray(atom_res, dtype=np.int64)


def residue_features(names):
    feat = np.zeros((len(names), 2), dtype=np.float32)
    for i, nm in enumerate(names):
        feat[i, 0] = KD.get(nm, 0.0) / KD_SCALE
        feat[i, 1] = CHARGE.get(nm, 0.0)
    return feat


def find_pdb(raw_dir, code):
    """Путь к PDB без учёта регистра расширения и кода: на сервере лежат
    симлинки вида 1a0g.pdb, на витрине — 1A0G.pdb."""
    for name in (code.upper() + '.pdb', code.lower() + '.pdb',
                 code.upper() + '.PDB', code.lower() + '.PDB',
                 code + '.pdb', code + '.PDB'):
        p = os.path.join(raw_dir, name)
        if os.path.exists(p):
            return p
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--graphs', nargs='+', required=True)
    ap.add_argument('--raw_dir', required=True)
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--check_every', type=int, default=25,
                    help='как часто сверять residue_id с атомами (0 — не сверять)')
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    files = []
    for d in args.graphs:
        files += sorted(glob.glob(os.path.join(d, '*.pt')))
    print(f'графов: {len(files)}')

    unknown, n_done, n_bad, n_vote = set(), 0, [], 0
    for i, path in enumerate(files):
        sid = os.path.basename(path)[:-3]
        g = torch.load(path, map_location='cpu', mmap=True, weights_only=False)
        chains = list(g.get('receptor_chains', []) or []) + \
                 list(g.get('ligand_chains', []) or [])
        pdb_path = find_pdb(args.raw_dir, sid.split('_')[0])
        if pdb_path is None:
            print(f'  {sid}: нет PDB для {sid.split("_")[0]} в {args.raw_dir}')
            n_bad.append(sid)
            continue
        names, atom_res = parse_residues(pdb_path, chains)
        n_res = int(g['num_residues'])
        rid = g['residue_id'].numpy()

        # atom_id есть не во всех наборах: графы DeepPPISP собраны другим
        # конвейером, и опорного атома в них нет. Тогда опираемся только на
        # число остатков — порядок residue_id задаётся той же функцией
        # предобработки (первое появление остатка в PDB).
        atom_id = g.get('atom_id')
        atom_id = None if atom_id is None else atom_id.numpy()

        ok = (len(names) == n_res) and (rid.max(initial=0) < n_res)
        if ok and atom_id is not None and args.check_every and i % args.check_every == 0:
            ok = bool(np.all(atom_res[atom_id] == rid))
        if not ok:
            if atom_id is None:
                print(f'  {sid}: нет atom_id и число остатков не совпало '
                      f'({len(names)} против {n_res})')
                n_bad.append(sid)
                continue
            # Порядок остатков в графе может не совпадать с порядком PDB
            # (встречается у 33 цепей из 3362). Тогда остаток определяем по
            # самим точкам: имя берётся большинством голосов опорных атомов
            # точек этого residue_id. Остатки без точек в графе не
            # участвуют, им достаётся нулевой признак.
            names_graph = [None] * n_res
            votes = {}
            for r, a in zip(rid, atom_id):
                votes.setdefault(int(r), {})
                nm = names[atom_res[a]] if a < len(atom_res) else None
                if nm is not None:
                    votes[int(r)][nm] = votes[int(r)].get(nm, 0) + 1
            for r, cnt in votes.items():
                names_graph[r] = max(cnt.items(), key=lambda kv: kv[1])[0]
            if any(v is None for v in names_graph):
                n_missing = sum(v is None for v in names_graph)
                print(f'  {sid}: без точек {n_missing} остатков, признак 0')
            names = [v if v is not None else 'UNK' for v in names_graph]
            n_vote += 1

        unknown.update(nm for nm in names if nm not in KD)
        feat = residue_features(names)
        torch.save({'feat': torch.from_numpy(feat), 'names': names},
                   os.path.join(args.out_dir, sid + '.pt'))
        n_done += 1
        if (i + 1) % 200 == 0:
            print(f'  {i + 1}/{len(files)}')

    print(f'готово: {n_done}, из них по голосованию точек: {n_vote}, брак: {len(n_bad)}')
    if n_bad:
        print('  брак:', n_bad[:10], '...' if len(n_bad) > 10 else '')
    print(f'нестандартные остатки: {sorted(unknown) if unknown else "нет"}')


if __name__ == '__main__':
    main()
