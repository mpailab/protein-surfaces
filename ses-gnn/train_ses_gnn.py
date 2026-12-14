#!/usr/bin/env python3
"""
train_deepppips_lazy.py

Версия train_deepppips.py с ленивой загрузкой графов.

Отличие только в источнике данных: вместо списка Data в памяти каждый
граф читается с диска по требованию (torch.utils.data.Dataset), поэтому
память не растёт с числом белков.

Модель, функция потерь, метрики, подбор порога и формат results.json —
идентичны train_deepppips.py, чтобы результаты были сопоставимы.

Пример:
    python train_deepppips_lazy.py ^
        --train_dir ./processed/graphs_dmasif_train ^
        --test_dir  ./processed/graphs_dmasif_test ^
        --out_dir   ./logs/dmasif_base ^
        --val_frac 0.1 --layers 8 --hidden 32 --heads 4 ^
        --epochs 80 --pool max --select_metric pr_auc --workers 2
"""

import os
import sys
import glob
import json
import time
import argparse
import warnings

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset
from torch_geometric.loader import DataLoader
from torch_geometric.data import Data
from torch_geometric.nn import TransformerConv
from tqdm import tqdm

_TQDM_KW = dict(file=sys.stderr, leave=True, dynamic_ncols=False,
                mininterval=5.0, ncols=80)
from sklearn.metrics import (
    roc_auc_score, average_precision_score, f1_score,
    precision_score, recall_score, matthews_corrcoef,
)

warnings.filterwarnings('ignore')


# ─────────────────────────────────────────────────────────────────────
# МОДЕЛЬ — 1:1 с train_deepppips.py
# ─────────────────────────────────────────────────────────────────────
class SimpleGNN(nn.Module):
    def __init__(self, in_dim=14, hidden=32, num_layers=12, heads=4, dropout=0.1):
        super().__init__()
        head_dim = hidden // heads
        self.lin_in = nn.Linear(in_dim, hidden)
        self.norm_in = nn.LayerNorm(hidden)
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(num_layers):
            self.convs.append(
                TransformerConv(hidden, head_dim, heads=heads, edge_dim=3,
                                dropout=dropout, root_weight=True, beta=False))
            self.norms.append(nn.LayerNorm(hidden))
        self.lin_out = nn.Linear(hidden, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, data):
        x = data.x
        x = F.gelu(self.norm_in(self.lin_in(x)))
        x = self.dropout(x)
        for i, conv in enumerate(self.convs):
            # PRE-LN: нормализуем вход в свёртку, residual остаётся скипом.
            # Последовательность post-LN (x = LN(x + conv(x))) при доминирующей
            # конв-ветке гасила межточечную дисперсию: на ep14 слой 7 терял 92 %,
            # накопленно до головы доходило 6e-06 против 1.1e-03 на ep01.
            x = x + self.dropout(F.gelu(conv(self.norms[i](x),
                                             data.edge_index,
                                             edge_attr=data.edge_attr)))
        return self.lin_out(x).squeeze(-1)


# ─────────────────────────────────────────────────────────────────────
# ЛЕНИВЫЕ ДАННЫЕ
# ─────────────────────────────────────────────────────────────────────
def list_files(path_dir, limit=None):
    files = sorted(glob.glob(os.path.join(path_dir, '*.pt')))
    if limit:
        files = files[:limit]
    return files


def sid_of(path):
    return os.path.splitext(os.path.basename(path))[0]



def random_rotation_matrix():
    """Случайная матрица SO(3), [3,3] float32."""
    try:
        from scipy.spatial.transform import Rotation as _R
        return torch.from_numpy(_R.random().as_matrix()).float()
    except Exception:
        A = torch.randn(3, 3)
        Q, Rm = torch.linalg.qr(A)
        d = torch.sign(torch.diag(Rm))
        Q = Q * d
        if torch.det(Q) < 0:
            Q[:, 0] = -Q[:, 0]
        return Q


def perturb_normals(normals, sigma=0.05):
    """Гауссов шум на нормалях с ре-нормализацией."""
    if sigma <= 0:
        return normals
    out = normals + torch.randn_like(normals) * sigma
    return out / out.norm(dim=-1, keepdim=True).clamp_min(1e-6)


# x = [нормаль(3), тип фрагмента SES(3), элемент(6), химия(2)] = 14
ABLATE_SLICES = {
    'norm': slice(0, 3),      # нормаль поверхности
    'patch': slice(3, 6),     # тип фрагмента SES
    'elem': slice(6, 12),     # элемент
    'chem': slice(12, 14),    # полярность/гидрофобность
    'verts': slice(0, 14),    # все признаки вершины
}


def to_data(d):
    """Строит PyG Data из словаря .pt (без копирования лишнего)."""
    graph = Data(
        x=d['x'].float(),
        pos=d['pos'].float(),
        edge_index=d['edge_index'].long(),
        edge_attr=d['edge_attr'].float(),
    )
    graph.residue_id = d['residue_id'].long()
    graph.num_residues = int(d['num_residues'])
    if 'point_gt' in d:
        graph.point_gt = d['point_gt'].long()
    if 'residue_gt' in d:
        graph.residue_gt = d['residue_gt'].long()
    elif 'point_gt' in d and 'residue_id' in d:
        # метки только по точкам (база dMaSIF): остаток интерфейсный,
        # если интерфейсна хотя бы одна его точка (max-правило)
        rid = graph.residue_id
        n_res = graph.num_residues
        res = torch.zeros(n_res, dtype=torch.long)
        res.scatter_reduce_(0, rid, graph.point_gt,
                            reduce='amax', include_self=True)
        graph.residue_gt = res
    return graph


def chem_path(chem_dir, sid):
    """Путь к файлу признаков без учёта регистра идентификатора.

    Имена графов dMaSIF — в верхнем регистре (1ACB_I.pt), наборы DeepPPISP
    собраны в нижнем (1acb_I). Один и тот же остаток, поэтому пробуем
    варианты, а не пересобираем каталог.
    """
    for cand in (sid, sid.upper(), sid.lower()):
        p = os.path.join(chem_dir, cand + '.pt')
        if os.path.exists(p):
            return p
    return None


class LazyGraphs(Dataset):
    """
    Датасет по списку путей: __getitem__ читает один .pt и сразу отдаёт Data.
    Память ограничена одним графом (плюс буфер DataLoader).
    """

    def __init__(self, files, sids=None, rotate=False, normal_noise=0.0,
                 ablate='none', chem_dir=None, drop_dead_cols=False,
                 drop_h_cols=False):
        self.files = list(files)
        self.sids = sids or [sid_of(f) for f in self.files]
        self.rotate = rotate
        self.normal_noise = normal_noise
        self.ablate = ablate
        self.chem_dir = chem_dir
        self.drop_dead_cols = drop_dead_cols
        self.drop_h_cols = drop_h_cols

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        d = torch.load(self.files[idx], map_location='cpu',
                       weights_only=False)
        if 'point_gt' not in d and 'residue_gt' not in d:
            raise RuntimeError(f"{self.sids[idx]}: нет меток")
        g = to_data(d)
        g.sid = self.sids[idx]

        # Графы новой сборки уже содержат 13 признаков (H исключён, химия
        # остаточная): подменять и выбрасывать в них нечего.
        native13 = g.x.shape[1] == 13

        if self.chem_dir and not native13:
            # Замена химических признаков (столбцы 12-13) на остаточные:
            # гидрофобность по Kyte-Doolittle и заряд остатка.
            cp = chem_path(self.chem_dir, self.sids[idx])
            if cp is not None:
                sc = torch.load(cp, map_location='cpu', weights_only=False)
                feat = sc['feat'] if isinstance(sc, dict) else sc
                if int(feat.shape[0]) != int(d['num_residues']):
                    raise RuntimeError(
                        f"{self.sids[idx]}: признаков {int(feat.shape[0])} "
                        f"на {int(d['num_residues'])} остатков — каталог "
                        f"{self.chem_dir} собран на других графах")
                g.x = g.x.clone()
                g.x[:, 12:14] = feat.to(g.x.dtype)[d['residue_id'].long()]

        if self.ablate in ABLATE_SLICES:
            g.x = g.x.clone()
            # Маски заданы для 14-мерной схемы; в 13-мерной элемент занимает
            # 6-10, а химия остатка — 11-12, поэтому срезы сдвигаются.
            if g.x.shape[1] == 13:
                slices13 = {'norm': slice(0, 3), 'patch': slice(3, 6),
                            'elem': slice(6, 11), 'chem': slice(11, 13),
                            'verts': slice(0, 13)}
                g.x[:, slices13[self.ablate]] = 0.0
            else:
                g.x[:, ABLATE_SLICES[self.ablate]] = 0.0
        elif self.ablate == 'edges':
            g.edge_attr = torch.zeros_like(g.edge_attr)

        if self.rotate or self.normal_noise > 0:
            x = g.x.clone()
            pos = g.pos.clone()
            if self.rotate:
                R = random_rotation_matrix()
                x[:, :3] = x[:, :3] @ R.T
                pos = pos @ R.T
            if self.normal_noise > 0:
                x[:, :3] = perturb_normals(x[:, :3], sigma=self.normal_noise)
            g.x = x
            g.pos = pos

        if self.drop_h_cols and not native13:
            # H (столбец 7) структурно мёртв: водороды не входят в построение
            # поверхности. Se (11) остаётся: он возможен, просто не встречается.
            keep = torch.tensor([0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13])
            g.x = g.x[:, keep]

        if self.drop_dead_cols and not native13:
            # Столбцы 7 (H) и 11 (Se) в этой выборке всегда нули: водороды
            # не входят в построение поверхности, селен встречается только
            # как MSE в HETATM и отбрасывается. Выбрасываем, вход 14 -> 12.
            keep = torch.tensor([0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 12, 13])
            g.x = g.x[:, keep]
        return g


def _load_meta(f):
    """
    Загружает файл так, чтобы не распаковывать тяжёлые тензоры.
    mmap=True читает только запрошенные поля (torch >= 2.1, zipfile-формат).
    При любой проблеме — обычная загрузка.
    """
    try:
        return torch.load(f, map_location='cpu', weights_only=False,
                          mmap=True)
    except Exception:
        return torch.load(f, map_location='cpu', weights_only=False)


def _cache_path(files):
    if not files:
        return None
    return os.path.join(os.path.dirname(files[0]), '_prefilter_cache_v1.json')


def _load_cache(files):
    cp = _cache_path(files)
    if not cp or not os.path.exists(cp):
        return {}
    try:
        with open(cp, encoding='utf-8') as fh:
            raw = json.load(fh)
        return {k: tuple(v) for k, v in raw.items()}
    except Exception:
        return {}


def _save_cache(files, table):
    cp = _cache_path(files)
    if not cp:
        return
    try:
        tmp = cp + f'.tmp{os.getpid()}'
        with open(tmp, 'w', encoding='utf-8') as fh:
            json.dump({k: list(v) for k, v in table.items()}, fh)
        os.replace(tmp, cp)
    except Exception as e:
        print(f'  ⚠️  кэш не сохранён: {e}')


def prefilter(files, drop_degenerate=True, verbose=True,
             max_points=None, max_edges=None):
    """
    Однократный проход по диску: отбрасывает файлы без меток, вырожденные
    (вся поверхность фон или вся интерфейс) и слишком крупные графы.

    max_points — отбросить белки с числом точек больше значения
    max_edges  — отбросить белки с числом рёбер больше значения
    Оба порога по умолчанию не заданы (None) — фильтр выключен.

    Возвращает (files, stats, dropped), где stats[sid] = доля
    положительных точек. Память: один граф за раз.
    """
    kept, stats, dropped = [], {}, []
    sizes = []

    cached = _load_cache(files)
    table = dict(cached)
    need = [f for f in files if sid_of(f) not in cached]
    reused = len(files) - len(need)
    if reused:
        print(f'  метаданные из кэша: {reused} файлов, '
              f'читать: {len(need)}', flush=True)

    # 2a. сначала разбираем кэшированные записи
    pending = []
    for f in files:
        sid = sid_of(f)
        if sid not in cached:
            pending.append(f)
            continue
        n_pts, n_edges, pr, err = cached[sid]
        if err:
            dropped.append((sid, err))
            continue
        if max_points is not None and n_pts > max_points:
            dropped.append((sid, f'too many points: {n_pts} > {max_points}'))
            continue
        if max_edges is not None and n_edges > max_edges:
            dropped.append((sid, f'too many edges: {n_edges} > {max_edges}'))
            continue
        if drop_degenerate and (pr < 0.001 or pr > 0.999):
            dropped.append((sid, f'degenerate pos_ratio={pr:.4f}'))
            continue
        stats[sid] = pr
        sizes.append((n_pts, n_edges))
        kept.append(f)

    # 2b. читаем только те, чего нет в кэше
    bar = tqdm(pending, desc='prefilter', mininterval=2.0,
               ncols=90, file=sys.stderr)
    for f in bar:
        sid = sid_of(f)
        try:
            d = _load_meta(f)
        except Exception as e:
            dropped.append((sid, f'load: {e}'))
            table[sid] = (0, 0, 0.0, f'load: {e}')
            continue
        if 'point_gt' not in d and 'residue_gt' not in d:
            dropped.append((sid, 'no labels'))
            continue

        n_pts = int(d['pos'].shape[0])
        n_edges = int(d['edge_index'].shape[1])

        if max_points is not None and n_pts > max_points:
            dropped.append((sid, f'too many points: {n_pts} > {max_points}'))
            table[sid] = (n_pts, n_edges, -1.0, '')
            del d
            continue
        if max_edges is not None and n_edges > max_edges:
            dropped.append((sid, f'too many edges: {n_edges} > {max_edges}'))
            table[sid] = (n_pts, n_edges, -1.0, '')
            del d
            continue

        if 'point_gt' in d:
            pr = float(d['point_gt'].float().mean())
        else:
            pr = float(d['residue_gt'].float().mean())
        if drop_degenerate and (pr < 0.001 or pr > 0.999):
            dropped.append((sid, f'degenerate pos_ratio={pr:.4f}'))
            del d
            continue

        stats[sid] = pr
        sizes.append((n_pts, n_edges))
        kept.append(f)
        table[sid] = (n_pts, n_edges, pr, '')
        del d
        bar.set_postfix(kept=len(kept), drop=len(dropped))

    if pending:
        _save_cache(files, table)
    if verbose:
        print(f'  проверено {len(files)}, оставлено {len(kept)}, '
              f'отброшено {len(dropped)}')
        if sizes:
            p_ = np.array([x[0] for x in sizes])
            e_ = np.array([x[1] for x in sizes])
            print(f'  размеры: точек медиана {int(np.median(p_))}, '
                  f'max {int(p_.max())}; рёбер медиана {int(np.median(e_))}, '
                  f'max {int(e_.max())}')
            print(f'  сумма точек {p_.sum()/1e6:.2f}M, '
                  f'сумма рёбер {e_.sum()/1e6:.2f}M')
        if dropped:
            for b, e in dropped[:5]:
                print(f'     {b}: {e}')
    return kept, stats, dropped


def split_by_protein(files, val_frac, seed):
    """Protein-level сплит по sid: белок не попадает в обе части."""
    sids = sorted({sid_of(f) for f in files})
    rng = np.random.RandomState(seed)
    rng.shuffle(sids)
    n_val = max(1, int(round(len(sids) * val_frac)))
    val_ids = set(sids[:n_val])
    tr = [f for f in files if sid_of(f) not in val_ids]
    va = [f for f in files if sid_of(f) in val_ids]
    return tr, va


# ─────────────────────────────────────────────────────────────────────
# LOSS / МЕТРИКИ — 1:1
# ─────────────────────────────────────────────────────────────────────
def point_labels(g):
    if hasattr(g, 'point_gt'):
        return g.point_gt
    return g.residue_gt[g.residue_id]


def focal_bce(logits, labels, gamma=2.0, alpha=None):
    """Focal loss: снижает вклад легко классифицируемых точек.

    Не меняет соотношение цены FN/FP сама по себе — это делает alpha.
    При alpha>0.5 позитивы получают больший вес.
    """
    ce = F.binary_cross_entropy_with_logits(logits, labels, reduction='none')
    p = torch.sigmoid(logits)
    pt = torch.where(labels > 0.5, p, 1 - p)
    w = (1.0 - pt) ** gamma
    if alpha is not None:
        w = w * torch.where(labels > 0.5,
                            torch.full_like(labels, alpha),
                            torch.full_like(labels, 1.0 - alpha))
    return (w * ce).mean()


def hard_negative_bce(logits, labels, hard_ratio=2.0, pos_weight=None):
    """BCE на подмножестве: все позитивы + k = hard_ratio * n_pos трудных негативов.

    ВАЖНО про смысл hard_ratio. Доля позитива в подмножестве равна
    p_eff = 1/(1+hard_ratio), поэтому относительная цена ошибок:

        цена FN / цена FP = p_eff/(1-p_eff) = 1/hard_ratio

    В данных позитива ~14.6 %, то есть без отбора FP дороже FN в 5.8 раза —
    модель спокойно предсказывает «всё фон». При hard_ratio=2 FN дороже FP
    в 2 раза, при 4 — в 4. Это и есть компенсация дисбаланса, её сохраняем.

    p_eff задаёт также точку равновесия константного предиктора
    z* = log(1/hard_ratio): при h=2 это -0.693. Если представления точек
    вырождаются, лучшее достижимое решение — константа, и модель садится
    ровно туда. Лосс тут ни при чём; лечится стабилизацией representations
    (pre-LN) и ценой ошибок, а не отключением отбора.

    pos_weight — дополнительный вес позитива поверх отбора.
    """
    pos = labels > 0.5
    n_pos = int(pos.sum().item())
    neg_idx = (~pos).nonzero(as_tuple=True)[0]
    n_neg = int(neg_idx.numel())
    if n_pos == 0 or n_neg == 0:
        return F.binary_cross_entropy_with_logits(
            logits, labels, pos_weight=pos_weight)

    k = min(n_neg, max(1, int(round(hard_ratio * n_pos))))
    hard = neg_idx[torch.topk(logits[neg_idx], k).indices]

    sel = torch.cat([pos.nonzero(as_tuple=True)[0], hard])
    per_point = F.binary_cross_entropy_with_logits(
        logits[sel], labels[sel], reduction='none')
    if pos_weight is not None:
        w = torch.ones_like(per_point)
        is_pos = labels[sel] > 0.5
        w = torch.where(is_pos, w * pos_weight, w)
        per_point = per_point * w
    return per_point.mean()


@torch.no_grad()
def probe_model_stats(model, data):
    """Диагностика головы на одном графе: не коллапсирует ли она.

    std_logit — главный индикатор: при здоровой модели 0.1-0.3,
    при коллапсе падает до 1e-6 (на сервере было 1.1e-07 на ep14,
    и уже 9.5e-05 на ep05 — окно ~9 эпох, чтобы вмешаться).
    """
    model.eval()
    z = model(data).float()
    h = None
    std_logit = float(z.std().item()) if z.numel() > 1 else 0.0
    model.train()
    return {'std_logit': std_logit,
            'logit_mean': float(z.mean().item()),
            'logit_min': float(z.min().item()),
            'logit_max': float(z.max().item())}


@torch.no_grad()
def infer(model, g, device):
    data = Data(
        x=g.x.to(device),
        edge_index=g.edge_index.to(device),
        edge_attr=g.edge_attr.to(device),
    )
    out = torch.sigmoid(model(data)).float().cpu().numpy()
    del data
    return out


def aggregate_to_residues(scores, residue_ids, n_res, mode='mean'):
    s = np.zeros(n_res, dtype=np.float64)
    c = np.zeros(n_res, dtype=np.int64)
    np.add.at(s, residue_ids, scores)
    np.add.at(c, residue_ids, 1.0)
    has = c > 0
    if mode == 'mean':
        s[has] /= c[has]
    else:
        m = np.full(n_res, -np.inf)
        np.maximum.at(m, residue_ids, scores)
        s = np.where(np.isfinite(m), m, 0.0)
    return s, has


@torch.no_grad()
def evaluate(model, dataset, device, pool='max'):
    """То же, что evaluate в train_deepppips.py, но читает по одному графу."""
    model.eval()
    pt_s, pt_y, rs, ry = [], [], [], []
    it = tqdm(range(len(dataset)), desc='eval', **_TQDM_KW)
    for i in it:
        g = dataset[i]
        sc = infer(model, g, device)
        y = point_labels(g).numpy()
        pt_s.append(sc)
        pt_y.append(y)

        rid = g.residue_id.numpy()
        r_s, has = aggregate_to_residues(sc, rid, g.num_residues, pool)
        idx = np.where(has)[0]
        rs.append(r_s[idx])
        ry.append(g.residue_gt.numpy()[idx] if hasattr(g, 'residue_gt')
                  else np.zeros(len(idx)))
        del g
        it.set_postfix(n=i + 1)
    return (np.concatenate(pt_s), np.concatenate(pt_y),
            np.concatenate(rs), np.concatenate(ry))


def metrics_at(labels, scores, threshold):
    pred = (scores >= threshold).astype(int)
    return {
        'f1': float(f1_score(labels, pred, zero_division=0)),
        'precision': float(precision_score(labels, pred, zero_division=0)),
        'recall': float(recall_score(labels, pred, zero_division=0)),
        'mcc': float(matthews_corrcoef(labels, pred)),
        'acc': float((pred == labels).mean()),
    }


def tune_threshold(labels, scores, metric='mcc'):
    """
    Векторизованный подбор порога: счётчики TP/FP/TN/FN по всем порогам
    за один проход через сортировку, без вызова sklearn на каждом шаге.
    Возвращает тот же (threshold, metrics), что и прежняя реализация.
    """
    labels = np.asarray(labels).astype(np.int8)
    scores = np.asarray(scores, dtype=np.float64)
    n = labels.size
    if n == 0:
        return 0.5, None

    order = np.argsort(-scores, kind='mergesort')
    y_sorted = labels[order]
    s_sorted = scores[order]

    # число позитивов среди первых k (k = 0..n)
    tp_cum = np.concatenate(([0], np.cumsum(y_sorted)))
    total_pos = int(tp_cum[-1])
    total_neg = n - total_pos

    best_t, best_v, best_m = 0.5, -np.inf, None
    for t in np.arange(0.05, 0.96, 0.005):
        # предсказано положительно: все точки со скором >= t
        k = int(np.searchsorted(-s_sorted, -t, side='right'))
        tp = int(tp_cum[k])
        fp = k - tp
        fn = total_pos - tp
        tn = total_neg - fp

        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * precision * recall / (precision + recall)
              if (precision + recall) else 0.0)
        denom = np.sqrt(float((tp + fp) * (tp + fn) *
                              (tn + fp) * (tn + fn)))
        mcc = ((tp * tn - fp * fn) / denom) if denom > 0 else 0.0
        acc = (tp + tn) / n if n else 0.0

        v = {'mcc': mcc, 'f1': f1}[metric]
        if v > best_v:
            best_v, best_t = v, float(t)
            best_m = {'f1': float(f1), 'precision': float(precision),
                      'recall': float(recall), 'mcc': float(mcc),
                      'acc': float(acc)}
    return best_t, best_m


def full_report(labels, scores, threshold, name):
    roc = float(roc_auc_score(labels, scores)) if len(np.unique(labels)) > 1 else 0.5
    pr = float(average_precision_score(labels, scores)) if len(np.unique(labels)) > 1 else 0.0
    m = metrics_at(labels, scores, threshold)
    m.update({'roc_auc': roc, 'pr_auc': pr,
              'threshold': threshold, 'pos_ratio': float(labels.mean()),
              'n': int(len(labels))})
    print(f'  ── {name} (th={threshold:.3f}) ──')
    print(f'     ROC-AUC {roc:.4f} | PR-AUC {pr:.4f} | F1 {m["f1"]:.4f} '
          f'| MCC {m["mcc"]:.4f} | ACC {m["acc"]:.4f}')
    return m


# ─────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--train_dir', required=True)
    ap.add_argument('--val_dir', default=None)
    ap.add_argument('--test_dir', default=None)
    ap.add_argument('--val_frac', type=float, default=0.15)
    ap.add_argument('--out_dir', required=True)

    ap.add_argument('--layers', type=int, default=8)
    ap.add_argument('--hidden', type=int, default=32)
    ap.add_argument('--heads', type=int, default=4)
    ap.add_argument('--in_dim', type=int, default=14)
    ap.add_argument('--dropout', type=float, default=0.1)

    ap.add_argument('--epochs', type=int, default=40)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--weight_decay', type=float, default=1e-4)
    ap.add_argument('--batch_size', type=int, default=1)
    ap.add_argument('--hard_ratio', type=float, default=2.0)
    ap.add_argument('--loss', default='hard', choices=['hard', 'focal', 'bce'],
                    help='hard — BCE на подмножестве (по умолчанию), '
                         'focal — focal loss, bce — полный BCE')
    ap.add_argument('--focal_gamma', type=float, default=2.0)
    ap.add_argument('--focal_alpha', type=float, default=0.75,
                    help='вес позитива в focal; 0.5 — без сдвига')
    ap.add_argument('--pos_weight', type=float, default=1.0,
                    help='Вес класса позитива в лоссе (1.0 = без изменения). '
                         'Цена FN относительно FP равна --pos_weight. '
                         'Не суммируется с другими весами: это единственная '
                         'ручка баланса классов')
    ap.add_argument('--pos_weight_auto', action='store_true',
                    help='Переопределить --pos_weight как (1-p)/p по данным '
                         '(полный баланс классов ~1:1)')
    ap.add_argument('--collapse_std', type=float, default=1e-3,
                    help='Порог std(logit) на пробе, ниже которого '
                         'считать коллапс головы и останавливаться')
    ap.add_argument('--bias_init', type=float, default=-2.0)

    ap.add_argument('--pool', choices=['mean', 'max'], default='max')
    ap.add_argument('--select_metric', choices=['roc_auc', 'pr_auc'],
                    default='pr_auc')
    ap.add_argument('--threshold_metric', choices=['mcc', 'f1'], default='mcc')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--patience', type=int, default=12)
    ap.add_argument('--num_threads', type=int, default=4)

    # ленивая загрузка
    ap.add_argument('--workers', type=int, default=0,
                    help='Процессы DataLoader (0 — загрузка в основном '
                         'процессе; на Windows безопаснее 0 или 2)')
    ap.add_argument('--keep_degenerate', action='store_true',
                    help='Не отбрасывать белки с нулевой/полной разметкой')
    ap.add_argument('--train_limit', type=int, default=None)
    ap.add_argument('--no_prefilter', action='store_true',
                    help='Пропустить предварительный проход по диску')
    ap.add_argument('--ablate', default='none',
                    choices=['none', 'norm', 'patch', 'elem', 'chem',
                             'verts', 'edges'],
                    help='Абляция группы признаков: patch — тип '
                         'фрагмента SES, elem — элемент, chem — '
                         'химия, verts — все признаки вершины, '
                         'edges — признаки рёбер')
    ap.add_argument('--drop_h_cols', action='store_true',
                    help='Выбросить только столбец H (индекс 7): вход 13. '
                         'Se остаётся — он физически возможен, хотя на наших '
                         'базах не встречается')
    ap.add_argument('--drop_dead_cols', action='store_true',
                    help='Выбросить структурно мёртвые столбцы H и Se '
                         '(индексы 7 и 11): вход становится 12-мерным. '
                         'Водороды в построении поверхности не участвуют, '
                         'селен в корпусе встречается только как MSE '
                         '(HETATM) и отбрасывается, поэтому оба столбца '
                         'всегда нули. Графы пересобирать не нужно.')
    ap.add_argument('--chem_dir', default=None,
                    help='Каталог с <ID>.pt = {feat: (num_residues, 2)}: '
                         'заменить столбцы 12-13 остаточными признаками '
                         '(гидрофобность Kyte-Doolittle, заряд остатка). '
                         'Собирается build_newchem.py')
    ap.add_argument('--rotate', action='store_true',
                    help='Аугментация вращением SO(3) (только train)')
    ap.add_argument('--normal_noise', type=float, default=0.0,
                    help='Шум на нормалях, sigma (только train)')
    ap.add_argument('--val_interval', type=int, default=1,
                    help='Как часто считать валидацию (по умолчанию каждую '
                         'эпоху). Первая и последняя эпохи считаются всегда.')
    ap.add_argument('--save_every_epoch', action='store_true', default=True,
                    help='Сохранять epNN.pt после каждой эпохи '
                         '(включено по умолчанию)')
    ap.add_argument('--no_save_every_epoch', action='store_false',
                    dest='save_every_epoch',
                    help='Отключить сохранение epNN.pt')
    ap.add_argument('--max_points', type=int, default=None,
                    help='Отбросить белки с числом точек больше значения '
                         '(например 20000)')
    ap.add_argument('--max_edges', type=int, default=None,
                    help='Отбросить белки с числом рёбер больше значения '
                         '(например 800000)')
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(args.num_threads)
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device:  {device}')
    print(f'Режим:   ленивая загрузка (workers={args.workers})')

    print('\nСписок train…')
    train_files = list_files(args.train_dir, args.train_limit)
    print(f'  файлов: {len(train_files)}')

    if args.no_prefilter:
        stats = {}
        dropped = []
    else:
        print('Предварительная проверка train…')
        train_files, stats, dropped = prefilter(
            train_files, drop_degenerate=not args.keep_degenerate,
            max_points=args.max_points, max_edges=args.max_edges)

    val_files = []
    if args.val_dir:
        print('Список val…')
        if os.path.isdir(args.val_dir):
            val_files = list_files(args.val_dir)
            if val_files and not args.no_prefilter:
                val_files, _, _ = prefilter(
                    val_files, drop_degenerate=not args.keep_degenerate,
                    max_points=args.max_points, max_edges=args.max_edges)
        if not val_files:
            print(f'  ⚠️  {args.val_dir} пуст или отсутствует')

    if not val_files:
        print(f'Режем val из train (val_frac={args.val_frac}, protein-level)')
        train_files, val_files = split_by_protein(
            train_files, args.val_frac, args.seed)

    print(f'  train={len(train_files)}  val={len(val_files)}  '
          f'test=отложено')

    if args.chem_dir:
        # Молча подставлять старые столбцы нельзя: конфигурация перестанет
        # быть той же. Поэтому отсутствие файла — ошибка, а не предупреждение.
        miss = [sid_of(f) for f in train_files + val_files
                if not os.path.exists(
                    os.path.join(args.chem_dir, sid_of(f) + '.pt'))]
        if miss:
            raise SystemExit(
                f'в {args.chem_dir} нет признаков для {len(miss)} графов '
                f'(например {miss[:5]}); пересоберите build_newchem.py')
        print(f'  новые химические признаки: {len(train_files) + len(val_files)} '
              f'графов из {args.chem_dir}')
    if not train_files or not val_files:
        raise SystemExit('Нет train/val графов — проверьте пути и метки.')

    # списки файлов — чтобы оценка могла воспроизвести тот же val
    for _nm, _lst in (('train', train_files), ('val', val_files)):
        with open(os.path.join(args.out_dir, f'{_nm}_files.txt'), 'w',
                  encoding='utf-8') as _fh:
            for _f in _lst:
                _fh.write(os.path.basename(_f) + '\n')

    _probe = torch.load(train_files[0], map_location='cpu', mmap=True,
                       weights_only=False)
    _dim = int(_probe['x'].shape[1])
    if _dim != args.in_dim:
        print(f'  размерность входа по графам: {_dim} (аргумент {args.in_dim})')
        args.in_dim = _dim
    if args.drop_h_cols:
        args.in_dim = 13
        print('  столбец H выброшен: вход 13 (Se оставлен)')
    if args.drop_dead_cols:
        args.in_dim = 12
        print('  столбцы H и Se выброшены: вход 12')

    train_ds = LazyGraphs(train_files, rotate=args.rotate,
                          normal_noise=args.normal_noise,
                          ablate=args.ablate, chem_dir=args.chem_dir,
                          drop_dead_cols=args.drop_dead_cols,
                          drop_h_cols=args.drop_h_cols)
    val_ds = LazyGraphs(val_files, ablate=args.ablate,
                        chem_dir=args.chem_dir,
                        drop_dead_cols=args.drop_dead_cols,
                        drop_h_cols=args.drop_h_cols)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                              shuffle=True, num_workers=args.workers)

    model = SimpleGNN(args.in_dim, args.hidden, args.layers,
                      args.heads, args.dropout).to(device)
    pos = (float(np.mean(list(stats.values()))) if stats else 0.2)
    # bias стартует в logit(pos_ratio) — равновесие ТОГО лосса, который
    # реально минимизируется. Прежние -2.0 были посчитаны под полный BCE
    # (logit(0.1462) = -1.765), но при старом лоссе оптимум был -0.693,
    # и градиент с -2.0 за ~4 эпохи уводил bias ровно туда.
    if args.bias_init is None:
        pos_clip = min(max(pos, 1e-3), 1 - 1e-3)
        bias0 = float(np.log(pos_clip / (1 - pos_clip)))
    else:
        bias0 = float(args.bias_init)
    with torch.no_grad():
        model.lin_out.bias.fill_(bias0)
    # Единственная ручка баланса классов: вес позитива.
    # 1.0 — без изменения; --pos_weight W — ручной; --pos_weight_auto —
    # (1-p)/p по данным, то есть полный баланс классов.
    if args.pos_weight_auto:
        pos_weight = float((1.0 - pos) / max(pos, 1e-3))
        pw_src = 'auto'
    elif abs(float(args.pos_weight) - 1.0) > 1e-12:
        pos_weight = float(args.pos_weight)
        pw_src = 'manual'
    else:
        pos_weight = None
        pw_src = 'off'
    if args.loss == 'hard' and args.hard_ratio > 0:
        _peff = 1.0 / (1.0 + args.hard_ratio)
        print(f'  hard mining: h={args.hard_ratio} -> '
              f'FN/FP={_peff/(1-_peff):.2f} (данные дают {pos/(1-pos):.3f}); '
              f'p_eff={_peff:.3f}')
    print(f'  train pos_ratio≈{pos:.4f}, bias_init={bias0:.4f} '
          f'(logit(pos_ratio)={np.log(pos/(1-pos)):.4f}), '
          f'pos_weight={pos_weight} ({pw_src})')

    # torch.nn.functional.binary_cross_entropy_with_logits требует тензор,
    # а не float; форма [1] даёт broadcast на вектор потерь.
    pos_weight_t = (None if pos_weight is None
                    else torch.tensor([float(pos_weight)], dtype=torch.float32,
                                      device=device))

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    best = {'score': -1.0, 'epoch': -1, 'path': None}
    history = []
    t0 = time.time()

    for ep in range(1, args.epochs + 1):
        model.train()
        losses = []
        pbar = tqdm(train_loader, desc=f'ep{ep:02d}',
                    total=len(train_loader), **_TQDM_KW)
        for batch in pbar:
            batch = batch.to(device)
            opt.zero_grad()
            logits = model(batch)
            y = (batch.point_gt.float() if hasattr(batch, 'point_gt')
                 else batch.residue_gt.float()[batch.residue_id])
            if args.loss == 'focal':
                loss = focal_bce(logits, y, gamma=args.focal_gamma,
                                 alpha=args.focal_alpha)
            elif args.hard_ratio > 0:
                loss = hard_negative_bce(logits, y, args.hard_ratio,
                                         pos_weight=pos_weight_t)
            else:
                loss = F.binary_cross_entropy_with_logits(
                    logits, y, pos_weight=pos_weight_t)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            losses.append(loss.item())
            pbar.set_postfix(loss=f'{np.mean(losses):.4f}',
                             n=f'{len(losses)}')
            del batch, logits, y, loss
        sched.step()

        # ── диагностика коллапса (P4) ──────────────────────────────────
        # Признаки отказа видны за ~9 эпох до смерти: на сервере std(logit)
        # падал до 9.5e-05 к ep05, а полный коллапс наступал на ep14.
        w_norm = float(model.lin_out.weight.detach().norm())
        b_val = float(model.lin_out.bias.detach())
        diag = {'w_out_norm': w_norm, 'b_out': b_val}
        with torch.no_grad():
            model.eval()
            probe = None
            # диагностика на одном валидационном графе (не на всём val)
            for _i in range(min(1, len(val_ds))):
                _pb = val_ds[_i].to(device)
                probe = probe_model_stats(model, _pb)
                del _pb
                break
            model.train()
        if probe is not None:
            diag.update(probe)
        print(f'  diag: ||w_out||={diag.get("w_out_norm", 0):.4f} '
              f'b_out={diag.get("b_out", 0):+.4f} '
              f'std_logit={diag.get("std_logit", float("nan")):.2e} '
              f'std_head_in={diag.get("std_head_in", float("nan")):.2e}',
              flush=True)

        collapse = (diag.get('std_logit') is not None
                    and diag['std_logit'] < args.collapse_std)

        do_val = (ep == 1 or ep == args.epochs
                  or ep % max(1, args.val_interval) == 0)

        if do_val:
            # Метрика отбора — ТОЧЕЧНАЯ (point_gt), как у dMaSIF.
            # Прежде брались rs/ry (остатки) — уровень DeepPPISP; на базе
            # dMaSIF он завышает PR на ~0.20 (ep11: 0.7357 остатки против
            # 0.5348 точки), потому что max-pool по остатку крупнее и чище.
            _pts, _pty, _rs, _ry = evaluate(model, val_ds, device, pool=args.pool)
            vs, vy = _pts, _pty
            if device.type == 'cuda':
                torch.cuda.empty_cache()

        if not do_val:
            v_score = float('nan')
        elif len(np.unique(vy)) < 2:
            print(f'  ⚠️ val: в метках {len(np.unique(vy))} класс(ов) — '
                  f'pr_auc не определён, score=0')
            v_score = 0.0
        elif np.unique(vs).size < 2:
            print(f'  ⚠️ val: все скоры одинаковы '
                  f'({float(vs.min()):.4f}) — модель ещё не различает')
            v_score = 0.0
        # Считаем ОБЕ метрики: решаем задачу по --select_metric, но пишем
        # обе в лог и историю. Причина: dMaSIF в tensorboard пишет ROC-AUC,
        # а мы до этого писали только PR-AUC. Сравнение 0.725 (PR) с 0.810 (ROC)
        # было сравнением разных шкал. Теперь доступны оба числа.
        v_roc = float(roc_auc_score(vy, vs))
        v_pr = float(average_precision_score(vy, vs))
        v_score = v_pr if args.select_metric == 'pr_auc' else v_roc

        history.append({'epoch': ep, 'train_loss': float(np.mean(losses)), 'val_roc_auc': v_roc, 'val_pr_auc': v_pr, 'val_' + args.select_metric: v_score, 'epoch_sec': float(time.time() - t0)})
        print(f'ep{ep:02d}  loss={np.mean(losses):.4f}  '
              f'val_roc={v_roc:.4f}  val_pr={v_pr:.4f}  '
              f'(select={args.select_metric})  '
              f'({time.time() - t0:.0f}s)', flush=True)

        improved = (not np.isnan(v_score)) and v_score > best['score']
        if args.save_every_epoch:
            torch.save(model.state_dict(),
                       os.path.join(args.out_dir, f'ep{ep:02d}.pt'))
        if improved:
            path = os.path.join(args.out_dir, 'best.pt')
            torch.save(model.state_dict(), path)
            best.update(score=v_score, epoch=ep, path=path)

        # пишем после обновления best, иначе в файле остаётся прошлая эпоха
        with open(os.path.join(args.out_dir, 'history.json'), 'w') as _hf:
            json.dump({'history': history,
                       'best_epoch': best['epoch'],
                       'best_score': best['score']}, _hf, indent=2)

        if collapse:
            print(f'  СТОП: коллапс головы на ep{ep} '
                  f'(std(logit)={diag["std_logit"]:.2e} < {args.collapse_std:.0e})')
            break

        if (do_val and not improved
                and ep - best['epoch'] >= args.patience):
            print(f'  early stop: нет улучшения {args.patience} эпох')
            break

    print(f"\n🏆 best epoch={best['epoch']}  val={best['score']:.4f}")
    model.load_state_dict(torch.load(best['path'], map_location=device))
    model.eval()

    _, _, vs, vy = evaluate(model, val_ds, device, pool=args.pool)
    th, val_m = tune_threshold(vy, vs, args.threshold_metric)
    print(f'  threshold по val ({args.threshold_metric}) = {th:.3f}')

    report = {'config': vars(args), 'best_epoch': best['epoch'],
              'val_best_score': best['score'], 'threshold': th,
              'history': history,
              'dropped': [{'id': b, 'reason': e} for b, e in dropped[:200]],
              'n_dropped': len(dropped)}

    if args.test_dir:
        print('Список test…')
        test_files = list_files(args.test_dir)
        # Тест не фильтруется вообще: ни по вырожденности, ни по размеру.
        # На базе dMaSIF фильтр max_points=20000 убирал 176 из 359 цепей
        # (54 % точек), и метрика считалась на подмножестве, смещённом
        # к мелким белкам: медиана теста 19952 точки против 11875 в train.
        # Оценка идёт на всех цепях батчами по одной (см. ниже).
        print(f'  test={len(test_files)}')

        if test_files:
            test_ds = LazyGraphs(test_files, chem_dir=args.chem_dir,
                                 drop_dead_cols=args.drop_dead_cols,
                                 drop_h_cols=args.drop_h_cols)
            pts, pty, rts, rty = evaluate(model, test_ds, device, pool=args.pool)
            report['test_point'] = full_report(pty, pts, th, 'TEST point-level')
            report['test_residue'] = full_report(rty, rts, th,
                                                 f'TEST residue-{args.pool}')
            th_p, _ = tune_threshold(pty, pts, args.threshold_metric)
            th_r, _ = tune_threshold(rty, rts, args.threshold_metric)
            report['test_point_optimistic'] = full_report(
                pty, pts, th_p, 'TEST point (th on TEST — optimistic)')
            report['test_residue_optimistic'] = full_report(
                rty, rts, th_r,
                f'TEST residue-{args.pool} (th on TEST — optimistic)')

    with open(os.path.join(args.out_dir, 'results.json'), 'w') as f:
        json.dump(report, f, indent=2)
    print(f"\n✅ Сохранено: {os.path.join(args.out_dir, 'results.json')}")
    print('   Сверка: dMaSIF (опубликовано) → ROC-AUC 0.87; '
          'PSMa w/o pretrain → AUROC 0.767 / AUPRC 0.462')


if __name__ == '__main__':
    main()
