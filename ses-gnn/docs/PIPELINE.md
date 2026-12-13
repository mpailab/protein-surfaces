# Пайплайн: как получить данные, обучить и оценить

Два независимых пути. Первый — база dMaSIF с нашей разметкой (основные
числа в статье), второй — бенчмарк DeepPPISP на уровне остатков.

---

## 1. База dMaSIF

### 1.1 Что нужно на входе

- `training.txt` (3003 цепи) и `testing.txt` (359 цепей) — списки вида
  `1A99_D`, по одной цепи в строке;
- структуры PDB для этих цепей — каталог `pdb_files/`;
- эталонные `.ply` dMaSIF/MaSIF — для сверки и для переноса меток.

### 1.2 Поверхность

```
python preprocess_single_chain_v2.py \
  --list training.txt --pdb_dir ./pdb_files --out_dir ./work/raw_dmasif_train
python preprocess_single_chain_v2.py \
  --list testing.txt  --pdb_dir ./pdb_files --out_dir ./work/raw_dmasif_test
```

Параметры сэмплера: радиус пробника 1.4 Å, целевая площадь 1 Å² на точку,
`oversample_factor 1.25`. Фактический шаг получается около 0.53 Å.

### 1.3 Граф

```
python build_graphs.py --raw_dir ./work/raw_dmasif_train \
  --out_dir ./work/graphs_dmasif_train --multiscale --max_neighbors 1000
python build_graphs.py --raw_dir ./work/raw_dmasif_test \
  --out_dir ./work/graphs_dmasif_test --multiscale --max_neighbors 1000
```

Радиусы 2 / 4 / 8 Å, FPS до 10 центроидов на масштаб, σ = 3.0.

### 1.4 Разметка

Наша, по правилу MaSIF: точка интерфейсна, если у неё нет соответствующей
точки поверхности комплекса в пределах `tau = 1.0 Å` при согласованных
нормалях.

```
python label_surface_masif.py --list training.txt --pdb_dir ./pdb_files \
  --out_dir ./work/graphs_dmasif_train --match_tol 1.0
```

Сверка с эталоном (необязательно): `compare_train_ply.py`, отчёт —
в разделе статьи о согласованности разметок.

Альтернатива — перенос метки с `.ply` на наши точки (для эксперимента
«обучение на эталонной разметке»):

```
python relabel_from_ply.py --graph_dir ./work/graphs_dmasif_train \
  --ply_dirs ./train-ply ./train-ply-missing \
  --out_dir ./work/graphs_dmasif_train_ply --gate 1.5
python relabel_from_ply.py --graph_dir ./work/graphs_dmasif_test \
  --ply_dirs ./testing-ply \
  --out_dir ./work/graphs_dmasif_test_ply --gate 1.5
```

Скрипт пишет копии графов, меняет `point_gt` и `residue_gt`, прежние метки
оставляет в `point_gt_old`.

### 1.5 Обучение

```
GPU=0 bash scripts/run_main_bce.sh                 # BCE, 8 слоёв, вся база
LAYERS=12 bash scripts/run_main_bce.sh             # 12 слоёв
```

Эквивалент вручную:

```
python train_ses_gnn.py \
  --train_dir work/graphs_dmasif_train --test_dir work/graphs_dmasif_test \
  --val_frac 0.1 --layers 8 --hidden 32 --heads 4 --pool max \
  --loss bce --hard_ratio 0 \
  --select_metric pr_auc --threshold_metric mcc \
  --max_points 20000 --workers 0 --seed 42 --save_every_epoch \
  --out_dir logs/main_bce --epochs 80 --patience 15
```

Прерывание и продолжение — тем же файлом:

```
python train_ses_gnn.py ... --resume logs/main_bce/ep46.pt
```

### 1.6 Оценка

```
RUN=logs/main_bce LAYERS=8 bash scripts/run_eval_ckpt.sh
```

`eval_checkpoints.py` загружает ту же реализацию модели, что и обучение, и
считает ROC-AUC/PR-AUC по всем точкам, порог — по MCC на валидации.

---

## 2. Бенчмарк DeepPPISP

### 2.1 Что нужно на входе

- списки `dset186_label.pkl`, `dset72_label.pkl`, `dset164_label.pkl`
  (метки остатков из DeepPPISP);
- структуры PDB для 422 белков;
- `deepppips_protein_labels.pkl` — словарь меток по остаткам.

### 2.2 Поверхность и граф

```
python preprocess_single_chain_v2.py --list missing164.txt \
  --pdb_dir ./pdb_download --out_dir ./work/raw_deepppips_test
python build_graphs.py --raw_dir ./work/raw_deepppips_test \
  --out_dir ./work/g_v2_test --multiscale --max_neighbors 1000
```

Аналогично для остальных наборов (`raw_deepppips_train`, `raw_deepppips_new164`,
`raw_deepppips_new186`).

### 2.3 Привязка остаточных меток

```
python attach_deepppips_labels.py --graph_dir ./work/g_v2_train \
  --labels_pkl deepppips_protein_labels.pkl \
  --seq_pkl dset186_sequence_data.pkl --list_pkl all_dset_list.pkl \
  --pdb_dir ./pdb_download2 --align_shift --overwrite
```

`--align_shift` разрешает расхождение нумерации ровно на один остаток при
совпадении последовательности не менее чем на 90 %.

### 2.4 Сплиты

```
python build_sets.py \
  --pkl186 dset186_label.pkl --pkl72 dset72_label.pkl --pkl164 dset164_label.pkl \
  --src_dirs ./work/g_v2_train_labeled ./work/g_v2_test_labeled \
             ./work/g_v2_new164_labeled ./work/g_v2_new186_labeled \
  --out_root ./work/deepppips_v2sets --val_frac 0.15 --seed 42 --overwrite
```

Получается 219 / 39 / 164.

### 2.5 Обучение и оценка

```
ROTATE=1 NOISE=0.05 OUT_SUFFIX=_aug bash scripts/run_deepppisp_bce.sh
LAYERS=12 bash scripts/run_deepppisp_bce.sh
```

Без аугментации — та же команда без `ROTATE` и `NOISE`. Метрики считаются
по остаткам, порог — по MCC на валидации.

---

## 3. Проверка данных

- `check_edges.py --dir <каталог> --n 30` — число рёбер на вершину и
  распределение расстояний;
- `check_dataset.py` — согласованность меток и числа остатков.

Ожидаемые ориентиры: рёбер на вершину около 40, доля интерфейса в тесте
dMaSIF около 0.11 по точкам, в DeepPPISP около 0.24 по остаткам.

## Константы протокола

`point_area` (площадь поверхности на точку SES) — параметр предобработки
с флагом `--point_area`; по умолчанию 1.0 Å². **Во всех экспериментах
статьи он равен 1.0** и не подкручивается под отдельные цепи: смена
плотности ломает сопоставимость графов между собой. Тот же статус у
радиусов (`2/4/8 Å`), `k_mid = k_global = 10`, `σ = 3.0` и
`max_neighbors = 1000`.

## Схема признаков (финальная)

Вход вершины — **13 чисел**: нормаль (3), тип фрагмента SES (3),
элемент multi-hot (5: C, O, N, S, Se), свойства остатка (2: заряд и
гидрофобность по Kyte--Doolittle, делённая на 4.5).

* Водород исключён структурно: атомы H не входят в построение
  поверхности, столбец был бы нулевым при любых данных. В тренере это
  поведение по умолчанию (`--keep_h` возвращает 14 входов только для
  воспроизведения старых чекпоинтов).
* Селен оставлен: он возможен (селеноцистеин, селенометионин), но в
  использованных наборах не встречается, так как модифицированные
  остатки приходят как HETATM и отбрасываются.
* Столбцы 12--13 считаются по остатку, а не по опорным атомам. Их готовит
  `build_newchem.py` в каталог признаков; тренер ждёт его в
  `processed/newchem` (значение `--chem_dir` по умолчанию). Для старых
  чекпоинтов можно передать `--chem_dir ''` и `--keep_h`, но числа,
  полученные так, в статье помечены как устаревшие.

Расчёт этих двух чисел уже перенесён в предобработку: `preprocess_single_chain_v2.py`
пишет 13-мерный `x` сразу (элемент multi-hot без H, свойства остатка),
поэтому каталог признаков и `--chem_dir` в финальном конвейере не нужны —
они остались только для пересчёта старых графов. Тренер определяет
размерность входа по самим графам.
