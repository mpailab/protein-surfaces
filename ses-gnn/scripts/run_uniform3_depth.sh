#!/usr/bin/env bash
# Глубина на однородном графе 3 Å — вторая половина оси tab:graph.
#
# Замороженная процедура та же, что во всей оси (иначе сравнивать нельзя):
#   --train_limit 2000 -> 1673 train / 186 val, --val_frac 0.1 --seed 42
#   --max_points 20000, hidden 32, heads 4, dropout 0.1
#   --loss bce --hard_ratio 0   (обычный BCE, без hard mining)
#   --epochs 20 --patience 99, без аугментации (ни поворота, ни шума)
#
# Меняется только граф: вместо мультимасштабного (0-2/2-4/4-8 Å) берётся
# однородный с радиусом 3 Å, собранный build_uniform3.sh. X — те же точки,
# та же разметка, та же химия.
#
# Схема признаков — 13 входов, как во всей волне: химия остатка подставляется
# из processed/newchem, столбец H выбрасывается (--chem_dir --drop_h_cols).
# Для графов, уже собранных в 13 входов, эти аргументы безвредны.
#
# Контроль для сравнения — tab:depth на 13 входах:
#   L=6 logs/nc_depth_L6, L=8 logs/nc_feats_none, L=10 logs/nc_depth_L10,
#   L=12 logs/nc_depth_L12.
#
# Запуск (GPU1):
#   cd /home/polovnikov/ses/server
#   nohup env GPU=1 LAYERS_LIST="6 8 10 12" bash run_uniform3_depth.sh \
#     > ../logs/run_uniform3_depth.log 2>&1 </dev/null &
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE=${CODE:-$(cd "$SCRIPT_DIR/.." && pwd)}
cd "$CODE" || { echo "нет каталога $CODE"; exit 1; }
mkdir -p logs

GPU=${GPU:-1}
LAYERS_LIST=${LAYERS_LIST:-"6 8 10 12"}
TRAIN=${TRAIN:-work/graphs_uniform3_train}
TEST=${TEST:-work/graphs_uniform3_test}
CHEM_DIR=${CHEM_DIR:-$CODE/processed/newchem}
MAX_POINTS=${MAX_POINTS:-20000}
TRAIN_LIMIT=${TRAIN_LIMIT:-2000}
OUT_PREFIX=${OUT_PREFIX:-logs/uniform3_L}

for d in "$TRAIN" "$TEST"; do
  [ -d "$d" ] || { echo "НЕТ КАТАЛОГА: $d (сначала build_uniform3.sh)"; exit 1; }
done
[ -d "$CHEM_DIR" ] || { echo "НЕТ КАТАЛОГА ПРИЗНАКОВ: $CHEM_DIR"; exit 1; }

for L in $LAYERS_LIST; do
  OUT="${OUT_PREFIX}${L}"
  if [ -f "$OUT/results.json" ]; then
    echo "=== $OUT уже посчитан, пропуск ==="
    continue
  fi
  if ! mkdir "$OUT.lock" 2>/dev/null; then
    echo "=== $OUT уже идёт в другом процессе, пропуск ==="
    continue
  fi
  echo "=== однородный 3 A, L=$L  $(date +%H:%M:%S)  GPU=$GPU ==="
  CUDA_VISIBLE_DEVICES="$GPU" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  python -u train_ses_gnn.py \
    --train_dir "$TRAIN" --test_dir "$TEST" \
    --val_frac 0.1 --layers "$L" --hidden 32 --heads 4 --pool max \
    --loss bce --hard_ratio 0 \
    --select_metric pr_auc --threshold_metric mcc \
    --max_points "$MAX_POINTS" --workers 0 --seed 42 --save_every_epoch \
    --chem_dir "$CHEM_DIR" --drop_h_cols \
    --out_dir "$OUT" --train_limit "$TRAIN_LIMIT" \
    --epochs 20 --patience 99 > "logs/uniform3_L${L}.log" 2>&1
  echo "L=$L завершён rc=$?"
  rmdir "$OUT.lock" 2>/dev/null

  python - "$OUT/results.json" "$L" <<'PY'
import json
import os
import sys

rp, L = sys.argv[1], sys.argv[2]
if not os.path.exists(rp):
    print('  [!] results.json не создан, смотреть log'); raise SystemExit
r = json.load(open(rp))
c = r['config']
h = r.get('history') or []
ok = (c.get('loss') == 'bce' and abs(float(c.get('hard_ratio', -1))) < 1e-9
      and int(c.get('layers', 0)) == int(L)
      and not c.get('rotate') and abs(float(c.get('normal_noise', 0))) < 1e-9)
print(f"  [{'OK' if ok else 'ОШИБКА'}] loss={c.get('loss')} "
      f"hard_ratio={c.get('hard_ratio')} layers={c.get('layers')} "
      f"rotate={c.get('rotate')} noise={c.get('normal_noise')}")
if h:
    b = max(h, key=lambda x: x['val_pr_auc'])
    t = r.get('test_point') or {}
    print(f"  эпох {len(h)}, best ep{b['epoch']}: val PR {b['val_pr_auc']:.4f} "
          f"ROC {b['val_roc_auc']:.4f}; TEST point ROC "
          f"{t.get('roc_auc', 0):.4f} PR {t.get('pr_auc', 0):.4f}")
PY
done

echo
echo "===== ГЛУБИНА НА ОДНОРОДНОМ 3 A ====="
python - "$OUT_PREFIX" <<'PY'
import json
import os
import sys

prefix = sys.argv[1]
print(f"{'L':>3s} {'val ROC':>8s} {'val PR':>8s} {'test ROC':>9s} {'test PR':>8s}")
for L in (6, 8, 10, 12):
    p = os.path.join(f'{prefix}{L}', 'results.json')
    if not os.path.exists(p):
        print(f'{L:3d}  нет results.json')
        continue
    r = json.load(open(p))
    h = r['history']
    b = max(h, key=lambda x: x['val_pr_auc'])
    t = r.get('test_point') or {}
    print(f"{L:3d} {b['val_roc_auc']:8.4f} {b['val_pr_auc']:8.4f} "
          f"{t.get('roc_auc', 0):9.4f} {t.get('pr_auc', 0):8.4f}")
PY
