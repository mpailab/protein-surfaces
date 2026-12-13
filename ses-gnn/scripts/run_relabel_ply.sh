#!/usr/bin/env bash
# Переразметка dMaSIF-графов: метка переносится с эталонного меша .ply
# на наши SES-точки. Оригиналы НЕ трогаются: результат пишется в отдельный
# каталог, старые метки сохраняются в поле point_gt_old.
#
# .ply на сервере лежат тремя каталогами (по listply.txt):
#   train-ply         2498
#   train-ply-missing  485
#   testing-ply        358
# поэтому поиск идёт по списку каталогов, а не по одному.
#
# Запуск (GPU не нужен):
#   cd /home/polovnikov/ses/server
#   nohup bash run_relabel_ply.sh > ../logs/run_relabel_ply.log 2>&1 </dev/null &
#
# Если корень другой:
#   PLY_ROOT=/путь/где/лежат/train-ply bash run_relabel_ply.sh
#
# Только тест:
#   SPLITS="test" bash run_relabel_ply.sh
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE=${CODE:-$(cd "$SCRIPT_DIR/.." && pwd)}
cd "$CODE" || { echo "нет каталога $CODE"; exit 1; }
mkdir -p logs

DATA=${DATA:-$CODE/work}
PLY_ROOT=${PLY_ROOT:-/home/polovnikov/ses}
GATE=${GATE:-1.5}
SPLITS=${SPLITS:-"train test"}
# Код на сервере лежит прямо в $CODE (без подкаталога code),
# в репозитории — в $CODE/code. Ищем в обоих местах.
resolve_py () {
  local name="$1"
  for cand in "$CODE/code/$name" "$CODE/$name"; do
    [ -f "$cand" ] && { echo "$cand"; return 0; }
  done
  echo ""
}

PY=${PY:-python}

REL=$(resolve_py relabel_from_ply.py)
[ -n "$REL" ] || { echo "НЕТ СКРИПТА relabel_from_ply.py ни в $CODE/code, ни в $CODE"; exit 1; }

# Набор каталогов .ply на каждый сплит.
ply_dirs_for () {
  local sp="$1"
  if [ "$sp" = "test" ]; then
    echo "$PLY_ROOT/testing-ply"
  else
    echo "$PLY_ROOT/train-ply $PLY_ROOT/train-ply-missing"
  fi
}

for sp in $SPLITS; do
  IN="$DATA/graphs_dmasif_${sp}"
  OUT="$DATA/graphs_dmasif_${sp}_ply"
  if [ ! -d "$IN" ]; then
    echo "=== $sp: нет $IN, пропуск ==="
    continue
  fi

  DIRS=""
  for d in $(ply_dirs_for "$sp"); do
    if [ -d "$d" ]; then
      DIRS="$DIRS $d"
    else
      echo "  [!] нет каталога $d"
    fi
  done
  if [ -z "$DIRS" ]; then
    echo "НЕТ КАТАЛОГОВ С .ply для $sp (искал в $PLY_ROOT)"
    echo "задайте корень: PLY_ROOT=/путь/ bash $0"
    exit 1
  fi

  n_in=$(ls "$IN"/*.pt 2>/dev/null | wc -l)
  n_out=$(ls "$OUT"/*.pt 2>/dev/null | wc -l)
  echo "=== $sp: вход $n_in, уже готово $n_out, gate=$GATE  $(date +%H:%M:%S) ==="
  echo "    ply: $DIRS"
  # shellcheck disable=SC2086
  "$PY" -u "$REL" \
    --graph_dir "$IN" --ply_dirs $DIRS --out_dir "$OUT" \
    --gate "$GATE" || { echo "ошибка на $sp"; exit 1; }
  n_out=$(ls "$OUT"/*.pt 2>/dev/null | wc -l)
  echo "=== $sp готово: $n_out файлов в $OUT ==="
done

echo "Оригиналы не изменялись. Новые каталоги: $DATA/graphs_dmasif_*_ply"
