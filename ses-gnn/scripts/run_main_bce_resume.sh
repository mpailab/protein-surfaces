#!/usr/bin/env bash
# ПРОДОЛЖЕНИЕ обучения с последнего чекпоинта (например, если прогон
# случайно остановили). Отличие от run_main_bce.sh: модель инициализируется
# из epNN.pt, история подтягивается из history.json, планировщик
# прокручивается на уже пройденные эпохи — расписание остаётся тем же
# косинусом от T_max=--epochs, что и в непрерывном прогоне.
#
# Чего НЕ восстанавливается: состояние оптимизатора (в чекпоинтах лежит
# только модель). Моменты Adam обнуляются, поэтому первые эпохи после
# продолжения идут чуть иначе. Для LR это неважно, для динамики — небольшая
# поправка, её надо оговорить при сравнении.
#
# Запуск (GPU1):
#   cd /home/polovnikov/ses/server
#   nohup env GPU=1 LAYERS=12 bash run_main_bce_resume.sh \
#     > ../logs/main_bce_L12_resume.log 2>&1 </dev/null &
#
# Другой каталог: OUT=logs/main_bce_ply LAYERS=8 ... bash run_main_bce_resume.sh
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE=${CODE:-$(cd "$SCRIPT_DIR/.." && pwd)}
cd "$CODE" || { echo "нет каталога $CODE"; exit 1; }
mkdir -p logs

TRAIN=${TRAIN:-work/graphs_dmasif_train}
TEST=${TEST:-work/graphs_dmasif_test}
LAYERS=${LAYERS:-12}
MAX_POINTS=${MAX_POINTS:-20000}
EPOCHS=${EPOCHS:-80}
GPU=${GPU:-1}
SEED=${SEED:-42}
OUT=${OUT:-}
LOG=${LOG:-}

if [ -z "$OUT" ]; then
  if [ "$LAYERS" = "8" ]; then OUT=logs/main_bce; else OUT=logs/main_bce_L${LAYERS}; fi
fi
LOG=${LOG:-${OUT}_resume.log}

RESUME_PY=""
for cand in "$CODE/code/train_ses_gnn.py" \
            "$CODE/train_ses_gnn.py"; do
  [ -f "$cand" ] && { RESUME_PY="$cand"; break; }
done
[ -n "$RESUME_PY" ] || { echo "НЕТ train_ses_gnn.py ни в $CODE/code, ни в $CODE"; exit 1; }

if [ ! -d "$OUT" ]; then
  echo "НЕТ КАТАЛОГА $OUT — продолжать нечего, запускайте run_main_bce.sh"
  exit 1
fi

LAST=$(ls "$OUT"/ep[0-9][0-9].pt 2>/dev/null | sort | tail -1)
if [ -z "$LAST" ]; then
  echo "В $OUT нет чекпоинтов epNN.pt — продолжать нечего"
  exit 1
fi

echo "=== продолжение $OUT с $(basename "$LAST") до $EPOCHS эпох  $(date +%H:%M:%S)  GPU=$GPU ==="
CUDA_VISIBLE_DEVICES="$GPU" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python -u "$RESUME_PY" \
  --train_dir "$TRAIN" --test_dir "$TEST" \
  --val_frac 0.1 --layers "$LAYERS" --hidden 32 --heads 4 --pool max \
  --loss bce --hard_ratio 0 \
  --select_metric pr_auc --threshold_metric mcc \
  --max_points "$MAX_POINTS" --workers 0 --seed "$SEED" --save_every_epoch \
  --resume "$LAST" \
  --out_dir "$OUT" \
  --epochs "$EPOCHS" --patience 15 > "$LOG" 2>&1
rc=$?
echo "продолжение завершено rc=$rc"

python - "$OUT/results.json" <<'PY'
import json, os, sys
rp = sys.argv[1]
if not os.path.exists(rp):
    print('  results.json не создан, смотреть лог'); raise SystemExit
r = json.load(open(rp))
c = r['config']; h = r.get('history', [])
print(f"  loss={c.get('loss')} hard_ratio={c.get('hard_ratio')} layers={c.get('layers')}")
if h:
    b = max(h, key=lambda x: x['val_pr_auc'])
    print(f"  эпох {len(h)}, best ep{b['epoch']}, val PR {b['val_pr_auc']:.4f} "
          f"ROC {b['val_roc_auc']:.4f}")
t = r.get('test_point', {})
print(f"  TEST: ROC {t.get('roc_auc',0):.4f} PR {t.get('pr_auc',0):.4f} "
      f"F1 {t.get('f1',0):.4f} MCC {t.get('mcc',0):.4f}")
PY
