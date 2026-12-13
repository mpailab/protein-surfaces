#!/usr/bin/env bash
# Ось глубины при полном BCE: L = 6, 10, 12.
# L=8 при BCE уже посчитан (hard0 на сервере, abl_bce_none локально).
# Замороженная процедура: 1673 train / 186 val, 20 эпох, patience 99, seed 42.
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE=${CODE:-$(cd "$SCRIPT_DIR/.." && pwd)}
cd "$CODE" || { echo "нет каталога $CODE"; exit 1; }
mkdir -p logs

GPU=${GPU:-1}
LAYERS_LIST="${LAYERS:-6 10 12}"
for L in $LAYERS_LIST; do
  OUT="logs/hpL${L}_bce"
  if [ -f "$OUT/results.json" ]; then
    echo "=== L=$L уже посчитан, пропуск ==="
    continue
  fi
  echo "=== L=$L  loss=bce  $(date +%H:%M:%S)  GPU=$GPU ==="
  CUDA_VISIBLE_DEVICES="$GPU" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  python -u train_ses_gnn.py \
    --train_dir work/graphs_dmasif_train --test_dir work/graphs_dmasif_test \
    --val_frac 0.1 --layers "$L" --hidden 32 --heads 4 --pool max \
    --loss bce --hard_ratio 0 \
    --select_metric pr_auc --threshold_metric mcc \
    --max_points 20000 --workers 0 --seed 42 --save_every_epoch \
    --out_dir "$OUT" --train_limit 2000 \
    --epochs 20 --patience 99 > "logs/hpL${L}_bce.log" 2>&1
  echo "L=$L завершён rc=$?"

  python - "$OUT/results.json" "$L" <<'PY'
import json, os, sys
rp, want = sys.argv[1], int(sys.argv[2])
if not os.path.exists(rp):
    print("  [!] results.json не создан"); sys.exit(0)
r = json.load(open(rp)); c = r['config']
ok = (c.get('loss') == 'bce') and abs(float(c.get('hard_ratio', -1))) < 1e-9 \
     and int(c.get('layers', -1)) == want
print(f"  [{'OK' if ok else 'ОШИБКА'}] layers={c.get('layers')} "
      f"loss={c.get('loss')} hard_ratio={c.get('hard_ratio')}")
PY
done

echo
echo "===== ГЛУБИНА ПРИ BCE ====="
python - <<'PY'
import json, os
rows = []
for L, name in ((6, 'hpL6_bce'), (8, 'hard0'), (10, 'hpL10_bce'), (12, 'hpL12_bce')):
    p = os.path.join('logs', name, 'results.json')
    if not os.path.exists(p):
        rows.append((L, None, None, None)); continue
    r = json.load(open(p)); h = r['history']
    if not h:
        rows.append((L, None, None, None)); continue
    b = max(h, key=lambda x: x['val_pr_auc'])
    rows.append((L, b['val_pr_auc'], b['val_roc_auc'], b['epoch']))
print(f"{'L':>3s} {'val PR':>8s} {'val ROC':>8s} {'ep':>3s}")
for L, pr, roc, ep in rows:
    if pr is None:
        print(f'{L:>3d}   —')
    else:
        print(f'{L:>3d} {pr:8.4f} {roc:8.4f} {ep:>3d}')
PY
