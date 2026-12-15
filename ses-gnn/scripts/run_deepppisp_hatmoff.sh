#!/usr/bin/env bash
# Переучивание DeepPPISP на ПЕРЕСОБРАННЫХ наборах (HETATM отброшены).
#
# Отличие от прежних прогонов:
#   * входные наборы — processed/deepppips_v2sets_hatmoff (сборка без HETATM:
#     в поверхность больше не попадают MSE, вода и лиганды; в старых наборах
#     из-за этого у 15 цепей был ненулевой «признак селена»);
#   * схема входов 13 признаков: H выброшен структурно, Se оставлен
#     (--drop_h_cols). Старый --drop_dead_cols (12) не используется;
#   * stderr пишется в тот же лог, чтобы поймать падение в тестовом блоке,
#     которое один раз осталось без трейсбека.
#
# Запуск (GPU0):
#   cd /home/polovnikov/ses/server
#   nohup env GPU=0 bash run_deepppisp_hatmoff.sh > ../logs/run_hatmoff.log 2>&1 </dev/null &
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE=${CODE:-$(cd "$SCRIPT_DIR/.." && pwd)}
cd "$CODE" || { echo "нет каталога $CODE"; exit 1; }
mkdir -p logs

GPU=${GPU:-0}
LAYERS=${LAYERS:-8}
EPOCHS=${EPOCHS:-38}
PATIENCE=${PATIENCE:-15}
BASE=${BASE:-processed/deepppips_v2sets_hatmoff}
TRAIN=${TRAIN:-$BASE/train}
VAL=${VAL:-$BASE/val}
TEST=${TEST:-$BASE/test}
CHEM_DIR=${CHEM_DIR:-$CODE/processed/newchem}
OUT=${OUT:-logs/deepppisp_hatmoff_L${LAYERS}}
LOG=${LOG:-${OUT}.log}
# Аугментация: поворот SO(3) и (опционально) шум нормалей. Расстояния и
# косинусы нормалей к повороту инвариантны, поэтому граф не пересобираем.
ROTATE=${ROTATE:-0}
NOISE=${NOISE:-0.0}
# GRAD_CHECKPOINT=1 — пересчёт активаций слоёв (для L=12 на 8 ГБ не хватает памяти)
GRAD_CHECKPOINT=${GRAD_CHECKPOINT:-0}

AUG_ARGS=()
if [ "$ROTATE" = "1" ]; then AUG_ARGS+=(--rotate); fi
if [ "$NOISE" != "0" ] && [ "$NOISE" != "0.0" ]; then AUG_ARGS+=(--normal_noise "$NOISE"); fi
GC_ARGS=()
if [ "$GRAD_CHECKPOINT" = "1" ]; then GC_ARGS+=(--grad_checkpoint); fi

TRAINER=""
for cand in "$CODE/train_deepppips_fixed.py" "$CODE/code/train_deepppips_fixed.py"; do
  [ -f "$cand" ] && { TRAINER="$cand"; break; }
done
[ -n "$TRAINER" ] || { echo "НЕТ train_deepppips_fixed.py"; exit 1; }

for d in "$TRAIN" "$VAL" "$TEST"; do
  [ -d "$d" ] || { echo "НЕТ КАТАЛОГА НАБОРА: $d (сначала пересборка)"; exit 1; }
done
[ -d "$CHEM_DIR" ] || { echo "НЕТ КАТАЛОГА ПРИЗНАКОВ: $CHEM_DIR"; exit 1; }

echo "=== DeepPPISP hatmoff  L=$LAYERS  $(date +%H:%M:%S)  GPU=$GPU ==="
echo "  train=$TRAIN"
echo "  chem=$CHEM_DIR (13 входов: H выброшен, Se оставлен)"
echo "  аугментация: rotate=$ROTATE normal_noise=$NOISE"
echo "  grad_checkpoint=$GRAD_CHECKPOINT"
CUDA_VISIBLE_DEVICES="$GPU" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python -u "$TRAINER" \
  --train_dir "$TRAIN" --val_dir "$VAL" --test_dir "$TEST" \
  --out_dir "$OUT" --layers "$LAYERS" --hidden 32 --heads 4 \
  --hard_ratio 0 --epochs "$EPOCHS" --patience "$PATIENCE" --seed 42 \
  --chem_dir "$CHEM_DIR" --drop_h_cols ${AUG_ARGS[@]+"${AUG_ARGS[@]}"} ${GC_ARGS[@]+"${GC_ARGS[@]}"} > "$LOG" 2>&1
echo "готово rc=$?  $(date +%H:%M:%S)"

python - "$OUT/results.json" <<'PY'
import json
import os
import sys

rp = sys.argv[1]
if not os.path.exists(rp):
    print('  [!] results.json не создан — смотреть лог (там stderr)')
    raise SystemExit
r = json.load(open(rp))
c = r['config']
print(f"  in_dim={c.get('in_dim')} layers={c.get('layers')} "
      f"chem={bool(c.get('chem_dir'))} drop_h={c.get('drop_h_cols')}")
for k in ('val_best_score', 'threshold'):
    print(f'  {k}: {r.get(k)}')
for k in ('test_point', 'test_residue'):
    d = r.get(k) or {}
    if d:
        print(f"  {k}: ROC {d.get('roc_auc', 0):.4f} PR {d.get('pr_auc', 0):.4f} "
              f"F1 {d.get('f1', 0):.4f} MCC {d.get('mcc', 0):.4f}")
PY
