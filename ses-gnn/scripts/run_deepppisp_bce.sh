#!/usr/bin/env bash
# DeepPPISP: повторные прогоны на исправленной архитектуре (pre-LN) с BCE.
#
# Раскладка: код — $CODE/code, скрипты — $CODE/server, данные — /data/Chem-new.
#
# Что исправлено: train_deepppips.py на сервере остался с post-LN
#   x = x + conv(x); x = LN(x)
# что гасило межточечную дисперсию (к 14-й эпохе слой 7 терял 92 %).
# Здесь используется code/train_deepppips_fixed.py с pre-LN:
#   x = x + dropout(gelu(conv(LN(x))))
# как в train_ses_gnn.py, на котором получены основные числа.
#
# Функция потерь: BCE по всем точкам. В train_deepppips.py BCE достижим
# только через --hard_ratio 0: при hard_ratio > 0 включается отбор
# трудных негативов. Значение проверяется после старта по results.json.
#
# Запуск (GPU 0 по умолчанию):
#   cd /home/polovnikov/ses/server
#   nohup bash run_deepppisp_bce.sh > ../logs/run_deepppisp_bce.log 2>&1 </dev/null &
#
# 12 слоёв — отдельным запуском, когда освободится карта:
#   LAYERS_LIST="12" OUT_SUFFIX=_L12 bash run_deepppisp_bce.sh
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE=${CODE:-$(cd "$SCRIPT_DIR/.." && pwd)}
cd "$CODE" || { echo "нет каталога $CODE"; exit 1; }
mkdir -p logs

GPU=${GPU:-0}
CHEM=${CHEM:-$CODE/processed/newchem}
LAYERS_LIST="${LAYERS:-8}"
OUT_SUFFIX=${OUT_SUFFIX:-}
EPOCHS=${EPOCHS:-40}
PATIENCE=${PATIENCE:-12}
SEED=${SEED:-42}
THREADS=${THREADS:-4}
# Аугментация: поворот SO(3) и шум нормалей. Для малой базы (219 белков)
# включаем так:  ROTATE=1 NOISE=0.05 OUT_SUFFIX=_aug bash run_deepppisp_bce.sh
ROTATE=${ROTATE:-0}
NOISE=${NOISE:-0.0}

AUG_ARGS=()
if [ "$ROTATE" = "1" ]; then AUG_ARGS+=(--rotate); fi
if [ "$NOISE" != "0" ] && [ "$NOISE" != "0.0" ]; then AUG_ARGS+=(--normal_noise "$NOISE"); fi

# Код на сервере лежит прямо в $CODE (без подкаталога code),
# в репозитории — в $CODE/code. Ищем в обоих местах.
resolve_py () {
  local name="$1"
  for cand in "$CODE/code/$name" "$CODE/$name"; do
    [ -f "$cand" ] && { echo "$cand"; return 0; }
  done
  echo ""
}

SCRIPT=${SCRIPT:-$(resolve_py train_deepppips_fixed.py)}
[ -n "$SCRIPT" ] || { echo "НЕТ СКРИПТА train_deepppips_fixed.py ни в $CODE/code, ни в $CODE"; exit 1; }

# Пути. DeepPPISP собирался ЛОКАЛЬНО в X:\Chem-new (processed/deepppips_v2sets),
# на сервере его никогда не запускали, поэтому work/deepppips_v2sets не существует.
# Один дефолт — перенесённый на сервер каталог; иначе задайте явно.
BASE=${BASE:-/home/polovnikov/ses/processed/deepppips_v2sets_hatmoff}
TRAIN=${TRAIN:-$BASE/train}
VAL=${VAL:-$BASE/val}
TEST=${TEST:-$BASE/test}

if [ ! -d "$TRAIN" ]; then
  echo "НЕТ КАТАЛОГА: $TRAIN"
  echo "DeepPPISP на сервере раньше не запускался (обучали локально в X:/Chem-new)."
  echo "Скопируйте processed/deepppips_v2sets на сервер или задайте:"
  echo "  TRAIN=... VAL=... TEST=... bash $0"
  exit 1
fi
for d in "$TRAIN" "$TEST"; do
  [ -d "$d" ] || { echo "НЕТ КАТАЛОГА: $d"; exit 1; }
done

for L in $LAYERS_LIST; do
  OUT="logs/deepppisp_bce_L${L}${OUT_SUFFIX}"
  if [ -f "$OUT/results.json" ]; then
    echo "=== L=$L уже посчитан, пропуск ==="
    continue
  fi

  EXTRA=()
  if [ -n "${VAL:-}" ] && [ -d "$VAL" ]; then
    EXTRA+=(--val_dir "$VAL")
  else
    echo "валидации нет, вырезаю 15 % из обучения"
    EXTRA+=(--val_frac 0.15)
  fi

  nfiles=$(ls "$TRAIN"/*.pt 2>/dev/null | wc -l)
  echo "=== DeepPPISP  L=$L  loss=BCE  aug(rot=$ROTATE,noise=$NOISE)  train=$nfiles  $(date +%H:%M:%S)  GPU=$GPU ==="
  CUDA_VISIBLE_DEVICES="$GPU" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  python -u "$SCRIPT" \
    --train_dir "$TRAIN" --test_dir "$TEST" "${EXTRA[@]}" \
    --layers "$L" --hidden 32 --heads 4 \
    --hard_ratio 0 --pool max --chem_dir "$CHEM" --drop_h_cols \
    --select_metric pr_auc --threshold_metric mcc \
    --bias_init -2.0 --dropout 0.1 \
    "${AUG_ARGS[@]}" \
    --epochs "$EPOCHS" --patience "$PATIENCE" \
    --num_threads "$THREADS" --seed "$SEED" \
    --out_dir "$OUT" > "logs/deepppisp_bce_L${L}${OUT_SUFFIX}.log" 2>&1
  rc=$?
  echo "L=$L завершён rc=$rc"

  python - "$OUT/results.json" "$L" <<'PY'
import json, os, sys
rp, L = sys.argv[1], sys.argv[2]
if not os.path.exists(rp):
    print(f'  L={L}: results.json нет, смотреть лог')
    raise SystemExit(0)
r = json.load(open(rp, encoding='utf-8'))
c = r['config']
print(f"  L={L}: loss={c['loss']} hard_ratio={c['hard_ratio']} "
      f"layers={c['layers']} best_ep={r['best_epoch']}")
t = r.get('test_residue') or r.get('test')
if t:
    print(f"  test: AUROC={t['roc_auc']:.4f} AUPRC={t['pr_auc']:.4f} "
          f"F1={t['f1']:.4f} MCC={t['mcc']:.4f}")
if abs(float(c['hard_ratio'])) > 1e-9:
    print('  ВНИМАНИЕ: hard_ratio != 0, это не BCE')
PY
done
