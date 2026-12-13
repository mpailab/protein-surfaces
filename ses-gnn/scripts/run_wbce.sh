#!/usr/bin/env bash
# Взвешенный BCE (WBCE) без hard mining: сетка --pos_weight.
#
# Контроль — полный BCE (hard0, val PR 0.5705 на той же подвыборке).
# Замороженная процедура: 1673 train / 186 val, 20 эпох, patience 99, seed 42.
# Оптимизатор AdamW, lr 1e-3 — общий для всех точек, без нормировки весов
# (масштаб лосса меняется вместе с весом, это часть эффекта).
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE=${CODE:-$(cd "$SCRIPT_DIR/.." && pwd)}
cd "$CODE" || { echo "нет каталога $CODE"; exit 1; }
mkdir -p logs

GPU=${GPU:-0}

run_one() {
  local name="$1"; shift
  local OUT="logs/$name"
  if [ -f "$OUT/results.json" ]; then
    echo "=== $name уже посчитан, пропуск ==="
    return 0
  fi
  echo "=== $name  $(date +%H:%M:%S)  GPU=$GPU ==="
  CUDA_VISIBLE_DEVICES="$GPU" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  python -u train_ses_gnn.py \
    --train_dir work/graphs_dmasif_train --test_dir work/graphs_dmasif_test \
    --val_frac 0.1 --layers 8 --hidden 32 --heads 4 --pool max \
    --loss bce --hard_ratio 0 "$@" \
    --select_metric pr_auc --threshold_metric mcc \
    --max_points 20000 --workers 0 --seed 42 --save_every_epoch \
    --out_dir "$OUT" --train_limit 2000 \
    --epochs 20 --patience 99 > "logs/$name.log" 2>&1
  echo "$name завершён rc=$?"

  python - "$OUT/results.json" "$name" <<'PY'
import json, os, sys
rp, name = sys.argv[1], sys.argv[2]
if not os.path.exists(rp):
    print(f"  [!] {name}: results.json не создан"); sys.exit(0)
r = json.load(open(rp)); c = r['config']; h = r['history']
print(f"  [{name}] loss={c.get('loss')} hard_ratio={c.get('hard_ratio')} "
      f"pos_weight={c.get('pos_weight')} auto={c.get('pos_weight_auto')}")
if h:
    b = max(h, key=lambda x: x['val_pr_auc'])
    print(f"  best ep{b['epoch']} val PR {b['val_pr_auc']:.4f} ROC {b['val_roc_auc']:.4f}")
PY
}

# контроль уже есть (hard0), здесь только взвешенные варианты
run_one wbce_pw2 --pos_weight 2
run_one wbce_pw3 --pos_weight 3
run_one wbce_pwauto --pos_weight_auto

echo
echo "===== WBCE ПРОТИВ BCE ====="
python - <<'PY'
import json, os
rows = []
for name, desc in (('hard0', 'BCE (контроль)'),
                   ('wbce_pw2', 'WBCE w=2'),
                   ('wbce_pw3', 'WBCE w=3'),
                   ('wbce_pwauto', 'WBCE auto (1-p)/p')):
    p = os.path.join('logs', name, 'results.json')
    if not os.path.exists(p):
        rows.append((desc, None, None, None)); continue
    r = json.load(open(p)); h = r['history']
    if not h:
        rows.append((desc, None, None, None)); continue
    b = max(h, key=lambda x: x['val_pr_auc'])
    pw = r['config'].get('pos_weight')
    src = 'auto' if r['config'].get('pos_weight_auto') else (pw or 'off')
    rows.append((desc, b['val_pr_auc'], b['val_roc_auc'], src))
base = next((r[1] for r in rows if r[0].startswith('BCE') and r[1]), None)
print(f"{'вариант':22s} {'PR':>7s} {'ROC':>7s} {'dPR':>8s} {'pw':>6s}")
for desc, pr, roc, src in rows:
    if pr is None:
        print(f'{desc:22s}   —'); continue
    d = (pr - base) if base is not None else 0.0
    print(f'{desc:22s} {pr:7.4f} {roc:7.4f} {d:+8.4f} {str(src):>6s}')
PY
