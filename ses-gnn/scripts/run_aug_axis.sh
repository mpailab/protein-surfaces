#!/usr/bin/env bash
# Ось аугментации на УКОРОЧЕННОЙ процедуре (как остальные абляции):
#   1673 train / 186 val, 20 эпох, patience 99, BCE, 8 слоёв, seed 42.
#
# Матрица: поворот вкл/выкл × шум нормалей 0 / 0.05 / 0.10.
# Комбинация (выкл, 0) НЕ запускается — это контроль, он уже посчитан:
#   hard0 / abl_bce_none: val PR 0.5705, ROC 0.8530.
#
# Запуск (GPU0 свободна):
#   cd /home/polovnikov/ses/server
#   nohup bash run_aug_axis.sh > ../logs/run_aug_axis.log 2>&1 </dev/null &
#
# Только часть матрицы:
#   CONFIGS="rn005 rn010" bash run_aug_axis.sh
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE=${CODE:-$(cd "$SCRIPT_DIR/.." && pwd)}
cd "$CODE" || { echo "нет каталога $CODE"; exit 1; }
mkdir -p logs

GPU=${GPU:-0}
CONFIGS=${CONFIGS:-"n005 n010 rot rn005 rn010"}

run_one () {
  local tag="$1" rot="$2" noise="$3"
  local OUT="logs/aug_${tag}"
  if [ -f "$OUT/results.json" ]; then
    echo "=== $tag уже посчитан, пропуск ==="
    return 0
  fi
  # Замок: два одновременно запущенных скрипта не должны писать в один каталог.
  if ! mkdir "$OUT.lock" 2>/dev/null; then
    echo "=== $tag уже идёт в другом процессе, пропуск ==="
    return 0
  fi
  local AUG=()
  [ "$rot" = "1" ] && AUG+=(--rotate)
  [ "$noise" != "0" ] && AUG+=(--normal_noise "$noise")

  echo "=== aug $tag  rotate=$rot noise=$noise  $(date +%H:%M:%S)  GPU=$GPU ==="
  CUDA_VISIBLE_DEVICES="$GPU" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  python -u train_ses_gnn.py \
    --train_dir work/graphs_dmasif_train --test_dir work/graphs_dmasif_test \
    --val_frac 0.1 --layers 8 --hidden 32 --heads 4 --pool max \
    --loss bce --hard_ratio 0 \
    --select_metric pr_auc --threshold_metric mcc \
    --max_points 20000 --workers 0 --seed 42 --save_every_epoch \
    "${AUG[@]}" \
    --out_dir "$OUT" --train_limit 2000 \
    --epochs 20 --patience 99 > "logs/aug_${tag}.log" 2>&1
  echo "  $tag rc=$?"

  python - "$OUT/results.json" "$tag" <<'PY'
import json, os, sys
rp, tag = sys.argv[1], sys.argv[2]
if not os.path.exists(rp):
    print(f'  {tag}: results.json нет'); raise SystemExit
r = json.load(open(rp)); h = r['history']
b = max(h, key=lambda x: x['val_pr_auc'])
print(f"  {tag}: ep{b['epoch']} val PR {b['val_pr_auc']:.4f} "
      f"ROC {b['val_roc_auc']:.4f}  (контроль 0.5705 / 0.8530)")
PY
  rmdir "$OUT.lock" 2>/dev/null
}

for cfg in $CONFIGS; do
  case "$cfg" in
    n005)  run_one n005  0 0.05 ;;
    n010)  run_one n010  0 0.10 ;;
    rot)   run_one rot   1 0 ;;
    rn005) run_one rn005 1 0.05 ;;
    rn010) run_one rn010 1 0.10 ;;
    *) echo "неизвестная конфигурация: $cfg" ;;
  esac
done

echo "готово. Контроль (без аугментации): hard0 = 0.5705 PR / 0.8530 ROC"
