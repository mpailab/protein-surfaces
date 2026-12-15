#!/usr/bin/env python3
"""
ИСПРАВЛЕНО 2026-12-11: pre-LN вместо post-LN в SimpleGNN.
train_deepppips.py

Обучение SES-GNN на DeepPPISP (residue-level), затем честная оценка на тесте
DeepPPISP с порогом, подобранным на ВАЛИДАЦИИ (не на тесте).

Зачем: закрыть строку "SES-GNN w/o pretrain" для Арены B, чтобы сравниваться
с PSMa w/o pretrain (ACC 0.767 / AUPRC 0.462) и dMaSIF-control (0.676 / 0.392).
PSMa: "threshold selected on validation set... kept fixed on the test set".

Ожидаемые входные каталоги (как в eval-скриптах проекта):
    --train_dir  graphs_deepppips_train_labeled/*.pt
    --val_dir    graphs_deepppips_val_labeled/*.pt
    --test_dir   graphs_deepppips_test_labeled/*.pt

Каждый .pt должен содержать:
    x [N,14], pos [N,3], edge_index [2,E], edge_attr [E,3],
    residue_id [N], num_residues (int),
    и ЛИБО point_gt [N], ЛИБО residue_gt [R]
    (см. attach_deepppips_labels.py).

Пример:
    python train_deepppips.py \
        --train_dir ./graphs_deepppips_train_labeled \
        --val_dir   ./graphs_deepppips_val_labeled \
        --test_dir  ./graphs_deepppips_test_labeled \
        --out_dir   ./logs/deepppips_8L_v2 \
        --layers 8 --hidden 32 --heads 4 --in_dim 14 \
        --epochs 40 --lr 1e-3 --hard_ratio 2.0 --bias_init -2.0
"""

import os
import json
import glob
import time
import argparse

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _grad_ckpt
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import TransformerConv
from sklearn.metrics import (
    roc_auc_score, average_precision_score, f1_score,
    precision_score, recall_score, matthews_corrcoef,
)

import warnings
warnings.filterwarnings('ignore')

def random_rotation_matrix():
    """Случайная матрица SO(3), [3,3] float32."""
    try:
        from scipy.spatial.transform import Rotation as _R
        return torch.from_numpy(_R.random().as_matrix()).float()
    except Exception:
        A = torch.randn(3, 3)
        Q, Rm = torch.linalg.qr(A)
        Q = Q * torch.sign(torch.diag(Rm))
        if torch.det(Q) < 0:
            Q[:, 0] = -Q[:, 0]
        return Q


def perturb_normals(normals, sigma=0.05):
    """Гауссов шум на нормалях с ре-нормализацией."""
    if sigma <= 0:
        return normals
    out = normals + torch.randn_like(normals) * sigma
    return out / out.norm(dim=-1, keepdim=True).clamp_min(1e-6)


def augment_batch(batch, rotate=False, normal_noise=0.0):
    """Поворот SO(3) и шум нормалей для батча.

    Расстояния и косинусы нормалей инвариантны к повороту, поэтому
    edge_attr и edge_index пересчитывать не нужно.
    """
    if not rotate and normal_noise <= 0:
        return batch
    x = batch.x.clone()
    pos = batch.pos.clone()
    if rotate:
        R = random_rotation_matrix().to(x.device)
        x[:, :3] = x[:, :3] @ R.T
        pos = pos @ R.T
    if normal_noise > 0:
        x[:, :3] = perturb_normals(x[:, :3], sigma=normal_noise)
    batch.x = x
    batch.pos = pos
    return batch



# ─────────────────────────────────────────────────────────────────────
# МОДЕЛЬ — 1:1 с residue_level_eval_deepppips.py (чтобы чекпоинты
# читались существующим eval-скриптом без изменений)
# ─────────────────────────────────────────────────────────────────────
class SimpleGNN(nn.Module):
    def __init__(self, in_dim=14, hidden=32, num_layers=12, heads=4, dropout=0.1,
                 grad_checkpoint=False):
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
        self.grad_checkpoint = grad_checkpoint

    def _layer(self, i, x, edge_index, edge_attr):
        conv, norm = self.convs[i], self.norms[i]
        return x + self.dropout(
            F.gelu(conv(norm(x), edge_index, edge_attr=edge_attr)))

    def forward(self, data):
        x = data.x
        x = F.gelu(self.norm_in(self.lin_in(x)))
        x = self.dropout(x)
        for i in range(len(self.convs)):
            # PRE-LN (как в train_ses_gnn.py): нормализуем вход
            # свёртки, residual остаётся скипом без нормировки.
            # Прежний post-LN (x = LN(x + conv(x))) гасил межточечную
            # дисперсию: к 14-й эпохе слой 7 терял 92 %.
            if self.grad_checkpoint and self.training:
                x = _grad_ckpt(self._layer, i, x, data.edge_index,
                               data.edge_attr, use_reentrant=False)
            else:
                x = self._layer(i, x, data.edge_index, data.edge_attr)
        return self.lin_out(x).squeeze(-1)


# ─────────────────────────────────────────────────────────────────────
# ДАННЫЕ
# ─────────────────────────────────────────────────────────────────────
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


def load_graphs(path_dir, limit=None, only_ids=None, chem_dir=None,
                drop_dead_cols=False, drop_h_cols=False):
    """Загружает .pt в память как PyG Data (графы небольшие, 10-20k точек)."""
    files = sorted(glob.glob(os.path.join(path_dir, '*.pt')))
    if only_ids is not None:
        files = [f for f in files
                 if os.path.splitext(os.path.basename(f))[0] in only_ids]
    if limit:
        files = files[:limit]
    graphs, skipped = [], []
    for f in files:
        base = os.path.splitext(os.path.basename(f))[0]
        try:
            d = torch.load(f, map_location='cpu', weights_only=False)
        except Exception as e:
            skipped.append((base, f'load: {e}'))
            continue

        if 'point_gt' not in d and 'residue_gt' not in d:
            skipped.append((base, 'no labels'))
            continue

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
        graph.sid = base

        # Графы новой сборки уже 13-мерные: подменять и выбрасывать нечего.
        native13 = graph.x.shape[1] == 13

        # Остаточные химические признаки вместо столбцов 12-13: заряд и
        # гидрофобность остатка по Kyte-Doolittle (build_newchem.py).
        if chem_dir and not native13:
            cp = chem_path(chem_dir, base)
            if cp is None:
                skipped.append((base, 'нет признаков в chem_dir'))
                continue
            sc = torch.load(cp, map_location='cpu', weights_only=False)
            feat = sc['feat'] if isinstance(sc, dict) else sc
            if int(feat.shape[0]) != int(graph.num_residues):
                skipped.append((base, 'число остатков не совпало'))
                continue
            graph.x = graph.x.clone()
            graph.x[:, 12:14] = feat.to(graph.x.dtype)[graph.residue_id]

        # H (столбец 7) и Se (11) в этой выборке всегда нули: водороды не
        # входят в построение поверхности, селен приходит только как MSE
        # (HETATM) и отбрасывается.
        if drop_h_cols and not native13:
            keep = torch.tensor([0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13])
            graph.x = graph.x[:, keep]
        if drop_dead_cols and not native13:
            keep = torch.tensor([0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 12, 13])
            graph.x = graph.x[:, keep]

        # вырожденные (всё фон или всё интерфейс) — в val они шумят
        if 'point_gt' in d:
            pr = float(graph.point_gt.float().mean())
            if pr < 0.001 or pr > 0.999:
                skipped.append((base, f'degenerate pos_ratio={pr:.4f}'))
                continue
        graphs.append(graph)
    if skipped:
        print(f'  ⚠️  skipped {len(skipped)}: ' +
              ', '.join(f'{b}({e})' for b, e in skipped[:5]) +
              (' …' if len(skipped) > 5 else ''))
    return graphs


def point_labels(g):
    """point_gt, а при его отсутствии — наследование residue_gt по residue_id."""
    if hasattr(g, 'point_gt'):
        return g.point_gt
    return g.residue_gt[g.residue_id]


# ─────────────────────────────────────────────────────────────────────
# LOSS: BCE + hard negative mining (как в основной модели проекта)
# ─────────────────────────────────────────────────────────────────────
def hard_negative_bce(logits, labels, hard_ratio=2.0):
    """top-k негативов по логиту + все позитивы. hard_ratio = k / n_pos."""
    pos = labels > 0.5
    n_pos = int(pos.sum().item())
    neg_idx = (~pos).nonzero(as_tuple=True)[0]
    if n_pos == 0 or neg_idx.numel() == 0:
        return F.binary_cross_entropy_with_logits(logits, labels)

    k = min(neg_idx.numel(), max(1, int(round(hard_ratio * n_pos))))
    neg_logits = logits[neg_idx]
    hard = neg_idx[torch.topk(neg_logits, k).indices]

    sel = torch.cat([pos.nonzero(as_tuple=True)[0], hard])
    return F.binary_cross_entropy_with_logits(logits[sel], labels[sel])


# ─────────────────────────────────────────────────────────────────────
# ИНФЕРЕНС / МЕТРИКИ
# ─────────────────────────────────────────────────────────────────────
@torch.no_grad()
def infer(model, g, device):
    data = Data(
        x=g.x.to(device),
        edge_index=g.edge_index.to(device),
        edge_attr=g.edge_attr.to(device),
    )
    return torch.sigmoid(model(data)).float().cpu().numpy()


def aggregate_to_residues(scores, residue_ids, n_res, mode='mean'):
    s = np.zeros(n_res, dtype=np.float64)
    c = np.zeros(n_res, dtype=np.int64)
    np.add.at(s, residue_ids, scores)
    np.add.at(c, residue_ids, 1.0)
    has = c > 0
    if mode == 'mean':
        s[has] /= c[has]
    else:  # max
        m = np.full(n_res, -np.inf)
        np.maximum.at(m, residue_ids, scores)
        s = np.where(np.isfinite(m), m, 0.0)
    return s, has


@torch.no_grad()
def evaluate(model, graphs, device, pool='max'):
    """Возвращает point-level и residue-level (пул) массивы скоров/меток."""
    model.eval()
    pt_s, pt_y, rs, ry = [], [], [], []
    for g in graphs:
        sc = infer(model, g, device)
        y = point_labels(g).numpy()
        pt_s.append(sc); pt_y.append(y)

        rid = g.residue_id.numpy()
        r_s, has = aggregate_to_residues(sc, rid, g.num_residues, pool)
        idx = np.where(has)[0]
        rs.append(r_s[idx])
        ry.append(g.residue_gt.numpy()[idx] if hasattr(g, 'residue_gt')
                  else np.zeros(len(idx)))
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
    """Подбор порога ТОЛЬКО на валидации."""
    best_t, best_v, best_m = 0.5, -2.0, None
    for t in np.arange(0.05, 0.96, 0.005):
        m = metrics_at(labels, scores, t)
        if m[metric] > best_v:
            best_v, best_t, best_m = m[metric], float(t), m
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
# MAIN
# ─────────────────────────────────────────────────────────────────────
def split_by_protein(graphs, val_frac, seed):
    """Детерминированный protein-level сплит: ни один белок не попадает в обе части."""
    sids = sorted({g.sid for g in graphs})
    rng = np.random.RandomState(seed)
    rng.shuffle(sids)
    n_val = max(1, int(round(len(sids) * val_frac)))
    val_ids = set(sids[:n_val])
    tr = [g for g in graphs if g.sid not in val_ids]
    va = [g for g in graphs if g.sid in val_ids]
    return tr, va


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--train_dir', required=True)
    ap.add_argument('--val_dir', default=None,
                    help='Если не задан — val режется из train по белкам (--val_frac)')
    ap.add_argument('--test_dir', default=None, required=False,
                    help='Не нужен, если задан --split_dir')
    ap.add_argument('--split_dir', default=None,
                    help='Каталог с train.txt/val.txt/test.txt (приоритетнее каталогов)')
    ap.add_argument('--dirs', nargs='+', default=None,
                    help='Каталоги с .pt для поиска файлов по split-спискам')
    ap.add_argument('--val_frac', type=float, default=0.15,
                    help='Доля белков из train, уходящих в val (если --val_dir нет)')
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
    ap.add_argument('--hard_ratio', type=float, default=2.0,
                    help='top-k негативов на позитив; 0 = обычный BCE')
    ap.add_argument('--bias_init', type=float, default=-2.0)
    ap.add_argument('--chem_dir', default=None,
                    help='Каталог <ID>.pt = {feat: (num_residues, 2)}: замена '
                         'столбцов 12-13 признаками остатка (build_newchem.py)')
    ap.add_argument('--drop_h_cols', action='store_true',
                    help='Выбросить только H (вход 13), Se оставить')
    ap.add_argument('--drop_dead_cols', action='store_true',
                    help='Выбросить мёртвые столбцы H и Se: вход 12 вместо 14')
    ap.add_argument('--rotate', action='store_true',
                    help='случайный поворот SO(3) на каждом шаге')
    ap.add_argument('--normal_noise', type=float, default=0.0,
                    help='sigma гауссова шума на нормалях')
    ap.add_argument('--grad_checkpoint', action='store_true',
                    help='пересчитывать активации слоёв при обратном проходе '
                         '(экономит память GPU ценой ~30% времени)')

    ap.add_argument('--pool', choices=['mean', 'max'], default='max',
                    help='агрегация точек в остаток при валидации/тесте')
    ap.add_argument('--select_metric', choices=['roc_auc', 'pr_auc'], default='pr_auc',
                    help='метрика выбора чекпоинта на val (уровень — --pool)')
    ap.add_argument('--threshold_metric', choices=['mcc', 'f1'], default='mcc')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--train_limit', type=int, default=None)
    ap.add_argument('--patience', type=int, default=12)
    ap.add_argument('--num_threads', type=int, default=4)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(args.num_threads)
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')

    print('Загрузка train…')
    if args.split_dir:
        def read_ids(nm):
            p = os.path.join(args.split_dir, f'{nm}.txt')
            with open(p) as f:
                return {ln.strip() for ln in f if ln.strip()}

        search_dirs = args.dirs or [args.train_dir] + ([args.test_dir] if args.test_dir else [])
        search_dirs = [d for d in search_dirs if d]
        print(f'  split_dir={args.split_dir}  поиск в: {search_dirs}')

        pool = []
        for d in search_dirs:
            pool.extend(load_graphs(d, chem_dir=args.chem_dir,
                                    drop_dead_cols=args.drop_dead_cols,
                            drop_h_cols=args.drop_h_cols))
        by_sid = {g.sid: g for g in pool}
        print(f'  суммарно графов в каталогах: {len(by_sid)}')

        def take(nm):
            ids = read_ids(nm)
            got = [by_sid[i] for i in ids if i in by_sid]
            missing = ids - set(by_sid)
            if missing:
                print(f'  ⚠️  {nm}: не найдено {len(missing)} из {len(ids)}: '
                      f'{sorted(missing)[:5]}')
            return got

        train, val, test = take('train'), take('val'), take('test')
    else:
        train = load_graphs(args.train_dir, args.train_limit,
                            chem_dir=args.chem_dir,
                            drop_dead_cols=args.drop_dead_cols,
                            drop_h_cols=args.drop_h_cols)
        if args.val_dir:
            print('Загрузка val…')
            val = load_graphs(args.val_dir, chem_dir=args.chem_dir,
                              drop_dead_cols=args.drop_dead_cols,
                            drop_h_cols=args.drop_h_cols)
        else:
            print(f'val_dir не задан → режем val из train (val_frac={args.val_frac}, protein-level)')
            train, val = split_by_protein(train, args.val_frac, args.seed)
        print('Загрузка test…')
        test = (load_graphs(args.test_dir, chem_dir=args.chem_dir,
                            drop_dead_cols=args.drop_dead_cols,
                            drop_h_cols=args.drop_h_cols)
                if args.test_dir else [])
    print(f'  train={len(train)}  val={len(val)}  test={len(test)}')
    if not train or not val:
        raise SystemExit('Нет train/val графов — проверьте пути и метки.')

    train_loader = DataLoader(train, batch_size=args.batch_size, shuffle=True)

    if args.drop_h_cols:
        args.in_dim = 13
        print('  столбец H выброшен: вход 13 (Se оставлен)')
    if args.drop_dead_cols:
        args.in_dim = 12
        print('  столбцы H и Se выброшены: вход 12')
    model = SimpleGNN(args.in_dim, args.hidden, args.layers,
                      args.heads, args.dropout,
                      grad_checkpoint=args.grad_checkpoint).to(device)
    with torch.no_grad():  # bias под базовый уровень положительного класса
        pos = np.mean([float(point_labels(g).float().mean()) for g in train])
        model.lin_out.bias.fill_(args.bias_init)
        print(f'  train pos_ratio={pos:.4f}, bias_init={args.bias_init}')

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    best = {'score': -1.0, 'epoch': -1, 'path': None}
    history = []
    t0 = time.time()

    for ep in range(1, args.epochs + 1):
        model.train()
        losses = []
        for batch in train_loader:
            batch = batch.to(device)
            batch = augment_batch(batch, args.rotate, args.normal_noise)
            opt.zero_grad()
            logits = model(batch)
            y = (batch.point_gt.float() if hasattr(batch, 'point_gt')
                 else batch.residue_gt.float()[batch.residue_id])
            if args.hard_ratio > 0:
                loss = hard_negative_bce(logits, y, args.hard_ratio)
            else:
                loss = F.binary_cross_entropy_with_logits(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            losses.append(loss.item())
        sched.step()

        # ── валидация (residue-level, пул как в eval) ──
        _, _, vs, vy = evaluate(model, val, device, pool=args.pool)
        if len(np.unique(vy)) < 2:
            v_score = 0.0
        elif args.select_metric == 'pr_auc':
            v_score = float(average_precision_score(vy, vs))
        else:
            v_score = float(roc_auc_score(vy, vs))

        history.append({'epoch': ep, 'train_loss': float(np.mean(losses)),
                        'val_' + args.select_metric: v_score})
        print(f'ep{ep:02d}  loss={np.mean(losses):.4f}  '
              f'val_{args.select_metric}={v_score:.4f}  '
              f'({time.time() - t0:.0f}s)')

        # чекпоинт каждой эпохи: после прогона остаётся вся траектория,
        # а не только лучшая точка (best.pt пишется ниже, как и раньше)
        torch.save(model.state_dict(),
                   os.path.join(args.out_dir, f'ep{ep:02d}.pt'))

        if v_score > best['score']:
            path = os.path.join(args.out_dir, 'best.pt')
            torch.save(model.state_dict(), path)
            best.update(score=v_score, epoch=ep, path=path)
        elif ep - best['epoch'] >= args.patience:
            print(f'  early stop: нет улучшения {args.patience} эпох')
            break

    print(f"\n🏆 best epoch={best['epoch']}  val={best['score']:.4f}")
    model.load_state_dict(torch.load(best['path'], map_location=device))
    model.eval()

    # ── порог подбирается на VALIDATION ──
    _, _, vs, vy = evaluate(model, val, device, pool=args.pool)
    th, val_m = tune_threshold(vy, vs, args.threshold_metric)
    print(f'  threshold по val ({args.threshold_metric}) = {th:.3f}')

    report = {'config': vars(args), 'best_epoch': best['epoch'],
              'val_best_score': best['score'], 'threshold': th,
              'history': history}

    # ── тест с ФИКСИРОВАННЫМ (val) порогом ──
    if test:
        pts, pty, rts, rty = evaluate(model, test, device, pool=args.pool)
        report['test_point'] = full_report(pty, pts, th, 'TEST point-level')
        report['test_residue'] = full_report(rty, rts, th,
                                             f'TEST residue-{args.pool}')
        # для справки — пороги, подобранные на тесте (помечаем как optimistic)
        th_p, _ = tune_threshold(pty, pts, args.threshold_metric)
        th_r, _ = tune_threshold(rty, rts, args.threshold_metric)
        report['test_point_optimistic'] = full_report(
            pty, pts, th_p, 'TEST point (th on TEST — optimistic)')
        report['test_residue_optimistic'] = full_report(
            rty, rts, th_r, f'TEST residue-{args.pool} (th on TEST — optimistic)')

    with open(os.path.join(args.out_dir, 'results.json'), 'w') as f:
        json.dump(report, f, indent=2)
    print(f"\n✅ Сохранено: {os.path.join(args.out_dir, 'results.json')}")
    print('   Сверка: PSMa w/o pretrain → ACC 0.767 / AUPRC 0.462; '
          'dMaSIF-control → 0.676 / 0.392')


if __name__ == '__main__':
    main()
