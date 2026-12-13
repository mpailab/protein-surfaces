#!/usr/bin/env bash
# Абляции признаков при полном BCE — серверная версия.
# Процедура заморожена, как во всех осях:
#   --train_limit 2000 -> 1673 train / 186 val
#   --val_frac 0.1 --seed 42 --epochs 20 --patience 99
#   --max_points 20000, 8 слоёв, hidden 32, heads 4, dropout 0.1
#   --loss bce --hard_ratio 0   (все негативы, без отбора трудных)
#
# Конфигурации: none (контроль), patch, elem, chem, verts, edges.
# Уже посчитанные пропускаются — можно доперезапускать.
# Логи и чекпоинты: logs/abl_bce_<conf>/ (epNN.pt, best.pt, results.json)
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE=${CODE:-$(cd "$SCRIPT_DIR/.." && pwd)}
cd "$CODE" || { echo "нет каталога $CODE"; exit 1; }
mkdir -p logs

GPU=${GPU:-0}
CONFIGS=${CONFIGS:-"none patch elem chem verts edges"}

for ab in $CONFIGS; do
  OUT="logs/abl_bce_${ab}"
  if [ -f "$OUT/results.json" ]; then
    echo "=== $ab уже посчитан, пропуск ==="
    continue
  fi
  # Замок: второй запуск на ту же конфигурацию не должен писать в тот же каталог.
  if ! mkdir "$OUT.lock" 2>/dev/null; then
    echo "=== $ab уже идёт в другом процессе, пропуск ==="
    continue
  fi
  echo "=== $ab  loss=bce  ablate=$ab  $(date +%H:%M:%S)  GPU=$GPU ==="
  CUDA_VISIBLE_DEVICES="$GPU" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  python -u train_ses_gnn.py \
    --train_dir work/graphs_dmasif_train --test_dir work/graphs_dmasif_test \
    --val_frac 0.1 --layers 8 --hidden 32 --heads 4 --pool max \
    --loss bce --hard_ratio 0 --ablate "$ab" \
    --select_metric pr_auc --threshold_metric mcc \
    --max_points 20000 --workers 0 --seed 42 --save_every_epoch \
    --out_dir "$OUT" --train_limit 2000 \
    --epochs 20 --patience 99 > "logs/abl_bce_${ab}.log" 2>&1
  echo "$ab завершён rc=$?"
  rmdir "$OUT.lock" 2>/dev/null

  python - "$OUT/results.json" "$ab" <<'PY'
import json, os, sys
rp, want = sys.argv[1], sys.argv[2]
if not os.path.exists(rp):
    print("  [!] results.json не создан"); sys.exit(0)
r = json.load(open(rp)); c = r['config']; h = r['history']
ok = (c.get('loss') == 'bce') and abs(float(c.get('hard_ratio', -1))) < 1e-9 \
     and c.get('ablate') == want
print(f"  [{'OK' if ok else 'ОШИБКА'}] loss={c.get('loss')} "
      f"hard_ratio={c.get('hard_ratio')} ablate={c.get('ablate')}")
if h:
    b = max(h, key=lambda x: x['val_pr_auc'])
    print(f"  best ep{b['epoch']} val PR {b['val_pr_auc']:.4f} "
          f"ROC {b['val_roc_auc']:.4f}")
PY
done

echo
echo "===== АБЛЯЦИИ ПРИЗНАКОВ (BCE) ====="
python - <<'PY'
import json, os
names = ['none', 'patch', 'elem', 'chem', 'verts', 'edges']
rows = {}
for n in names:
    p = os.path.join('logs', f'abl_bce_{n}', 'results.json')
    if not os.path.exists(p):
        continue
    r = json.load(open(p)); h = r['history']
    if not h:
        continue
    b = max(h, key=lambda x: x['val_pr_auc'])
    rows[n] = (b['val_roc_auc'], b['val_pr_auc'], b['epoch'])
base = rows.get('none', (0, 0, 0))[1]
print(f"{'конфиг':8s} {'ROC':>7s} {'PR':>7s} {'dPR':>8s} {'ep':>3s}")
for n in names:
    if n not in rows:
        print(f'{n:8s}  —')
        continue
    roc, pr, ep = rows[n]
    print(f'{n:8s} {roc:7.4f} {pr:7.4f} {pr-base:+8.4f} {ep:>3d}')
PY
