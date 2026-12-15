#!/usr/bin/env bash
# Воспроизведение чисел статьи: все оси одним скриптом.
#
# Стадии (STAGE):
#   main    L=8 и L=12 на полной базе (tab:dmasif)
#   rot     L=12 с поворотом на полной базе (строка rot в tab:dmasif)
#   rot14   L=14 с поворотом на полной базе (проверка глубины)
#   depth   L=6/10/12 на укороченной процедуре (tab:depth); L=8 — контроль
#   feats   абляции признаков (tab:feats): none norm patch elem chem edges verts
#   aug     поворот на укороченной процедуре (tab:aug)
#   drop    dropout 0 / 0.05 / 0.2 при L=8 (контроль — 0.1)
#   loss    hard h=2 и focal при L=8 (tab:loss); BCE — контроль
#   focal   focal L=12 с поворотом на полной базе
#   full    лучшая конфигурация на всех графах, без обрезки 20k точек
#   all     main, depth, feats, aug, loss, focal
#
# Контроль один: nc_feats_none (L=8, BCE, без аугментации, укороченная
# процедура). Он же служит строкой L=8 в tab:depth и BCE в tab:loss.
#
# Входы: 13 признаков (H выброшен, химия остатка из processed/newchem).
# NATIVE13=1 — для графов новой предобработки, где 13 признаков уже внутри.
#
# Запуск (из корня проекта или из scripts/):
#   nohup env GPU=0 STAGE=main bash scripts/run_experiments.sh > logs/wave_main.log 2>&1 </dev/null &
#   nohup env GPU=1 STAGE=feats bash scripts/run_experiments.sh > logs/wave_feats.log 2>&1 </dev/null &
#
# Готовые конфигурации пропускаются по наличию results.json, замок
# logs/nc_*.lock не даёт запустить дубль.
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE=${CODE:-$(cd "$SCRIPT_DIR/.." && pwd)}
cd "$CODE" || { echo "нет каталога $CODE"; exit 1; }
mkdir -p logs

GPU=${GPU:-0}
STAGE=${STAGE:-main}
# Работаем на СУЩЕСТВУЮЩИХ графах: точки, рёбра и метки менять не нужно,
# химия и H живут только в столбцах x. Признаки остатка подставляются из
# CHEM_DIR, столбец H выбрасывается — на выходе 13 входов, как в статье.
# NATIVE13=1 — для графов, собранных новой предобработкой (там уже 13).
TRAIN=${TRAIN:-work/graphs_dmasif_train}
TEST=${TEST:-work/graphs_dmasif_test}
CHEM_DIR=${CHEM_DIR:-$CODE/processed/newchem}
NATIVE13=${NATIVE13:-0}
# MAXP=0 — не обрезать поверхности (по умолчанию 20000 точек, как в статье)
MAXP=${MAXP:-20000}
MP_ARGS=()
if [ "$MAXP" != "0" ]; then MP_ARGS+=(--max_points "$MAXP"); fi
FEAT_ARGS=()
if [ "$NATIVE13" != "1" ]; then FEAT_ARGS+=(--chem_dir "$CHEM_DIR" --drop_h_cols); fi
TRAINER=""
for cand in "$CODE/train_ses_gnn.py" "$CODE/code/train_ses_gnn.py"; do
  [ -f "$cand" ] && { TRAINER="$cand"; break; }
done
[ -n "$TRAINER" ] || { echo "НЕТ train_ses_gnn.py"; exit 1; }
for d in "$TRAIN" "$TEST"; do
  [ -d "$d" ] || { echo "НЕТ КАТАЛОГА ГРАФОВ: $d"; exit 1; }
done
if [ "$NATIVE13" != "1" ]; then
  [ -d "$CHEM_DIR" ] || { echo "НЕТ КАТАЛОГА ПРИЗНАКОВ: $CHEM_DIR"; exit 1; }
fi

# run <имя> <доп. аргументы...>
run() {
  local name="$1"; shift
  local out="logs/nc_${name}"
  if [ -f "$out/results.json" ]; then
    echo "=== $name уже посчитан, пропуск ==="
    return 0
  fi
  if ! mkdir "$out.lock" 2>/dev/null; then
    echo "=== $name уже идёт, пропуск ==="
    return 0
  fi
  echo "=== $name  $(date +%H:%M:%S)  GPU=$GPU ==="
  CUDA_VISIBLE_DEVICES="$GPU" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  python -u "$TRAINER" \
    --train_dir "$TRAIN" --test_dir "$TEST" \
    --val_frac 0.1 --hidden 32 --heads 4 --pool max \
    --loss bce --hard_ratio 0 \
    --select_metric pr_auc --threshold_metric mcc \
    ${MP_ARGS[@]+"${MP_ARGS[@]}"} --workers 0 --seed 42 --save_every_epoch \
    "${FEAT_ARGS[@]}" \
    --out_dir "$out" "$@" > "logs/nc_${name}.log" 2>&1
  echo "  rc=$?  $(date +%H:%M:%S)"
  rmdir "$out.lock" 2>/dev/null
  python - "$out/results.json" "$name" <<'PY'
import json
import os
import sys

rp, name = sys.argv[1], sys.argv[2]
if not os.path.exists(rp):
    print(f'  [!] {name}: results.json нет — смотреть лог'); raise SystemExit
r = json.load(open(rp))
h = r.get('history') or []
b = max(h, key=lambda x: x['val_pr_auc']) if h else {}
t = r.get('test_point') or {}
print(f"  in_dim={r['config'].get('in_dim')} ep={b.get('epoch')} "
      f"val PR {b.get('val_pr_auc', 0):.4f}; TEST ROC {t.get('roc_auc', 0):.4f} "
      f"PR {t.get('pr_auc', 0):.4f} F1 {t.get('f1', 0):.4f} MCC {t.get('mcc', 0):.4f}")
PY
}

stage_main() {
  run "main_L8"  --layers 8  --epochs 80 --patience 15
  run "main_L12" --layers 12 --epochs 80 --patience 15
}
stage_depth() {
  # L=8 не считаем: это ровно контроль абляций (nc_feats_none) — те же
  # данные, сплит, seed и число слоёв, поэтому строка L=8 в tab:depth
  # берётся из него.
  for L in 3 6 10 12; do
    run "depth_L${L}" --layers "$L" --train_limit 2000 --epochs 20 --patience 99
  done
}
stage_feats() {
  # chem не считаем: после удаления химического блока в обеих схемах
  # остаются нормаль, тип фрагмента и опорные элементы.
  for ab in none norm patch elem edges verts; do
    run "feats_${ab}" --layers 8 --ablate "$ab" --train_limit 2000 --epochs 20 --patience 99
  done
}
stage_rot() {
  # строка L=12, rot: 13 входов, поворот, полная база
  run "main_L12_rot" --layers 12 --rotate --epochs 80 --patience 15
}
stage_rot14() {
  # проверка глубины за пределами L=12: 14 слоёв с поворотом
  run "main_L14_rot" --layers 14 --rotate --epochs 80 --patience 15
}
stage_drop() {
  # dropout при L=8: контроль — 0.1 (nc_feats_none), отдельно не считаем
  run "drop_0"   --layers 8 --dropout 0.0  --train_limit 2000 --epochs 20 --patience 99
  run "drop_005" --layers 8 --dropout 0.05 --train_limit 2000 --epochs 20 --patience 99
  run "drop_02"  --layers 8 --dropout 0.2  --train_limit 2000 --epochs 20 --patience 99
}
stage_aug() {
  run "aug_rot" --layers 8 --rotate --train_limit 2000 --epochs 20 --patience 99
}
stage_full() {
  # лучшая конфигурация (BCE, L=12, поворот) на ВСЕХ графах: без обрезки
  # поверхностей до 20000 точек, то есть train 3003 цепи вместо 2775
  run "full_L12_rot" --layers 12 --rotate --epochs 80 --patience 15
}
stage_focal() {
  # focal на полной базе с поворотом: проверка, что лучшая по валидации
  # функция потерь не меняется от аугментации
  run "focal_L12_rot" --layers 12 --loss focal --focal_gamma 2.0 --focal_alpha 0.75 \
      --rotate --epochs 80 --patience 15
}
stage_loss() {
  # BCE (loss=BCE) — это тот же nc_feats_none, отдельно не повторяем.
  run "loss_h2" --layers 8 --loss hard --hard_ratio 2 --train_limit 2000 --epochs 20 --patience 99
  run "loss_focal" --layers 8 --loss focal --focal_gamma 2.0 --focal_alpha 0.75 \
      --train_limit 2000 --epochs 20 --patience 99
}

case "$STAGE" in
  main)  stage_main ;;
  depth) stage_depth ;;
  feats) stage_feats ;;
  aug)   stage_aug ;;
  loss)  stage_loss ;;
  rot)   stage_rot ;;
  rot14) stage_rot14 ;;
  drop)  stage_drop ;;
  focal) stage_focal ;;
  full)  stage_full ;;
  all)   stage_main; stage_depth; stage_feats; stage_aug; stage_loss; stage_focal ;;
  *) echo "неизвестный STAGE=$STAGE: допустимо main depth feats aug loss focal rot rot14 drop full all"; exit 1 ;;
esac

echo
echo "===== СВОДКА (logs/nc_*) ====="
python - <<'PY'
import glob
import json
import os

rows = []
for p in sorted(glob.glob('logs/nc_*/results.json')):
    r = json.load(open(p))
    h = r.get('history') or []
    if not h:
        continue
    b = max(h, key=lambda x: x['val_pr_auc'])
    t = r.get('test_point') or {}
    rows.append((os.path.basename(os.path.dirname(p))[3:], b['val_roc_auc'],
                 b['val_pr_auc'], t.get('roc_auc', 0), t.get('pr_auc', 0),
                 t.get('f1', 0), t.get('mcc', 0)))
print(f"{'конфигурация':16s} {'valROC':>7s} {'valPR':>7s} {'tROC':>6s} {'tPR':>6s} {'tF1':>6s} {'tMCC':>6s}")
for r in rows:
    print(f'{r[0]:16s} {r[1]:7.4f} {r[2]:7.4f} {r[3]:6.4f} {r[4]:6.4f} {r[5]:6.4f} {r[6]:6.4f}')
PY
