#!/usr/bin/env bash
# Оценка лучшего чекпоинта прогона на тестовой части dMaSIF.
#
# Используется ПРОЕКТНЫЙ eval_checkpoints.py: он загружает ту же реализацию
# модели, что и обучение (--impl v2|v3 => train_deepppips_lazy_vN), поэтому
# нормировка совпадает с чекпоинтом. Отдельный eval_checkpoint.py содержит
# собственную post-LN модель и годится только для старых post-LN чекпоинтов.
#
# Метрики: по всем точкам (протокол P1). Балансировка 1:1 не выполняется —
# она делается отдельно и только по запросу.
#
# Запуск (лучший чекпоинт main_bce_L12):
#   cd /home/polovnikov/ses/server
#   bash run_eval_ckpt.sh
#
# Другой прогон/слои:
#   RUN=logs/main_bce LAYERS=8 bash run_eval_ckpt.sh
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE=${CODE:-$(cd "$SCRIPT_DIR/.." && pwd)}
cd "$CODE" || { echo "нет каталога $CODE"; exit 1; }
mkdir -p logs

RUN=${RUN:-logs/main_bce_L12}
LAYERS=${LAYERS:-12}
TEST=${TEST:-work/graphs_dmasif_test}
TRAIN=${TRAIN:-work/graphs_dmasif_train}
IMPL=${IMPL:-v4}          # единственная актуальная реализация
TOP=${TOP:-1}             # сколько лучших по val проверять на тесте
DEVICE=${DEVICE:-auto}
GPU=${GPU:-1}

EVAL=""
for cand in "$CODE/eval_checkpoints.py" "$CODE/code/eval_checkpoints.py"; do
  [ -f "$cand" ] && { EVAL="$cand"; break; }
done
[ -n "$EVAL" ] || { echo "НЕТ eval_checkpoints.py ни в $CODE, ни в $CODE/code"; exit 1; }
[ -d "$RUN" ] || { echo "НЕТ КАТАЛОГА ПРОГОНА: $RUN"; exit 1; }

echo "=== eval $RUN  layers=$LAYERS  impl=$IMPL  по всем точкам  $(date +%H:%M:%S) ==="
CUDA_VISIBLE_DEVICES="$GPU" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python -u "$EVAL" \
  --run_dir "$RUN" --train_dir "$TRAIN" --test_dir "$TEST" \
  --impl "$IMPL" --layers "$LAYERS" \
  --test_top "$TOP" --device "$DEVICE" \
  --out "$RUN/eval_best.json"
