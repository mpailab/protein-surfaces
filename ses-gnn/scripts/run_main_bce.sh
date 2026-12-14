#!/usr/bin/env bash
# Полный BCE на ПОЛНОЙ обучающей базе.
#
# Отличие от main_v2 (контроль, hard h=2): только функция потерь.
# Всё остальное повторяет main_v2 один в один:
#   8 слоёв, hidden 32, heads 4, dropout 0.1, lr 1e-3, wd 1e-4,
#   bias_init -2.0, max_points 20000, val_frac 0.1, seed 42,
#   patience 15, epochs 80, select pr_auc, threshold mcc, вся база.
#
# ВАЖНО: --loss bce сам по себе не даёт полный BCE.
# В train_ses_gnn.py ветка выбора лосса:
#     if args.loss == 'focal':   focal_bce(...)
#     elif args.hard_ratio > 0:  hard_negative_bce(...)   <-- дефолт 2.0
#     else:                      binary_cross_entropy_with_logits(...)
# Поэтому --hard_ratio 0 передаётся ЯВНО, и после старта проверяется
# фактический конфиг в results.json.
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE=${CODE:-$(cd "$SCRIPT_DIR/.." && pwd)}
cd "$CODE" || { echo "нет каталога $CODE"; exit 1; }
mkdir -p logs

# Пути и каталог результата переопределяются переменными, чтобы тот же
# скрипт запускался на другой разметке: меняются ТОЛЬКО пути.
#   TRAIN=work/graphs_dmasif_train_ply TEST=work/graphs_dmasif_test_ply \
#   OUT=logs/main_bce_ply bash run_main_bce.sh
#
# 12 слоёв на обычной базе (всё прочее как у main_bce):
#   LAYERS=12 bash run_main_bce.sh   -> logs/main_bce_L12
TRAIN=${TRAIN:-work/graphs_dmasif_train}
TEST=${TEST:-work/graphs_dmasif_test}
# 13 входов: химия остатка подставляется, столбец H выбрасывается.
# NATIVE13=1 — если графы собраны новой предобработкой и уже 13-мерные.
CHEM_DIR=${CHEM_DIR:-processed/newchem}
NATIVE13=${NATIVE13:-0}
FEAT_ARGS=()
if [ "$NATIVE13" != "1" ]; then
  FEAT_ARGS+=(--chem_dir "$CHEM_DIR" --drop_h_cols)
fi
LAYERS=${LAYERS:-8}
MAX_POINTS=${MAX_POINTS:-20000}
# Аугментация: поворот SO(3) и шум нормалей (только на обучении).
ROTATE=${ROTATE:-0}
NOISE=${NOISE:-0.0}
AUG_ARGS=()
if [ "$ROTATE" = "1" ]; then AUG_ARGS+=(--rotate); fi
if [ "$NOISE" != "0" ] && [ "$NOISE" != "0.0" ]; then AUG_ARGS+=(--normal_noise "$NOISE"); fi
if [ -z "${OUT:-}" ]; then
  if [ "$LAYERS" = "8" ]; then OUT=logs/main_bce; else OUT=logs/main_bce_L${LAYERS}; fi
fi
LOG=${LOG:-$OUT.log}
GPU=${GPU:-0}

for d in "$TRAIN" "$TEST"; do
  [ -d "$d" ] || { echo "НЕТ КАТАЛОГА: $d"; exit 1; }
done

if [ -f "$OUT/results.json" ]; then
  echo "=== $OUT уже посчитан, пропуск ==="
  exit 0
fi

echo "=== $OUT (BCE)  train=$TRAIN  test=$TEST  $(date +%H:%M:%S)  GPU=$GPU ==="
CUDA_VISIBLE_DEVICES=$GPU PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python -u train_ses_gnn.py \
  --train_dir "$TRAIN" --test_dir "$TEST" \
  --val_frac 0.1 --layers "$LAYERS" --hidden 32 --heads 4 --pool max \
  --loss bce --hard_ratio 0 \
  --select_metric pr_auc --threshold_metric mcc \
  --max_points "$MAX_POINTS" --workers 0 --seed 42 --save_every_epoch \
  "${FEAT_ARGS[@]}" "${AUG_ARGS[@]}" \
  --out_dir "$OUT" \
  --epochs 80 --patience 15 > "$LOG" 2>&1
echo "$OUT завершён rc=$?"

python - "$OUT/results.json" <<'PY'
import json, os, sys
rp = sys.argv[1]
if not os.path.exists(rp):
    print("  [!] results.json не создан"); raise SystemExit
r = json.load(open(rp)); c = r['config']; h = r['history']
got_loss, got_h = c.get('loss'), float(c.get('hard_ratio'))
ok = (got_loss == 'bce') and abs(got_h) < 1e-9
print(f"  [{'OK' if ok else 'ОШИБКА'}] loss={got_loss} hard_ratio={got_h} "
      f"(ожидалось bce, 0.0)")
if not ok:
    print("  [!] ушло в hard-ветку — результаты несравнимы с BCE")
if h:
    b = max(h, key=lambda x: x['val_pr_auc'])
    print(f"  эпох {len(h)}, best ep{b['epoch']}, val PR {b['val_pr_auc']:.4f} "
          f"ROC {b['val_roc_auc']:.4f}")
t = r.get('test_point', {})
print(f"  TEST: ROC {t.get('roc_auc',0):.4f} PR {t.get('pr_auc',0):.4f} "
      f"F1 {t.get('f1',0):.4f} MCC {t.get('mcc',0):.4f} thr {t.get('threshold',0):.3f}")
PY
