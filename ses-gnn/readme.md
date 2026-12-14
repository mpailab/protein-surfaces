# SES-GNN: предсказание сайтов связывания белок–белок на SES-поверхности

Код, на котором получены числа статьи. Задача — поточечная классификация
молекулярной поверхности (solvent-excluded surface, SES) на «склонную к
связыванию» и «фон».

Метод: SES строится аналитически из сферических, тороидальных и возвратных
фрагментов; точки образуют мультимасштабный граф (рёбра 0–2, 2–4, 4–8 Å);
классификатор — стек `TransformerConv` (edge-featured graph attention),
pre-LN, hidden 32, 4 головы; базовая конфигурация — 8 слоёв, итоговая в
статье — 12; функция потерь — BCE.

## Две задачи и два пайплайна

| база | разметка | уровень метрик | запуск |
|---|---|---|---|
| dMaSIF (359 тестовых цепей) | наша, по правилу MaSIF | точки (`P1`, все точки) | `scripts/run_main_bce.sh` |
| DeepPPISP (219/39/164) | остатки из бенчмарка | остатки (агрегация max) | `scripts/run_deepppisp_bce.sh` |

Подробные команды обеих цепочек — `docs/PIPELINE.md`.

## Установка

```
pip install -r requirements.txt
```

`torch_geometric` нужен для `TransformerConv`. `torch_cluster`, `pyg-lib`,
`torch_scatter` необязательны: код работает без них.

## Раскладка данных

```
work/
  graphs_dmasif_train/   graphs_dmasif_test/    # наша разметка, 3003 / 359
  graphs_dmasif_*_ply/                          # опционально: метки с .ply
  deepppips_v2sets/{train,val,test}/            # 219 / 39 / 164
pdb_files/                                      # структуры PDB
ply_files/                                      # эталонные .ply dMaSIF
                                                # (то же, что 01-benchmark_surfaces)
```

Поверхности dMaSIF в релизе разложены по кускам: `train-ply` (2498 цепей)
и отдельно `train-ply-missing` (485 — поверхности, досчитанные позже), плюс
`testing-ply`. Поддерживаются оба варианта: `relabel_from_ply.py --ply_dirs`
принимает один каталог или несколько, а `run_relabel_ply.sh` подставляет их
по порядку. Поэтому годится и плоский `ply_files/` целиком, и старая
нарезка из двух-трёх каталогов:

```
--ply_dirs ply_files
--ply_dirs train-ply train-ply-missing
```

## Быстрый старт

```
# обучение на базе dMaSIF, BCE, 8 слоёв
GPU=0 bash scripts/run_main_bce.sh

# оценка (все точки, порог по валидации)
RUN=logs/main_bce LAYERS=8 bash scripts/run_eval_ckpt.sh

# бенчмарк DeepPPISP (BCE + аугментация)
ROTATE=1 NOISE=0.05 OUT_SUFFIX=_aug bash scripts/run_deepppisp_bce.sh
```

Пути и параметры берутся из переменных окружения (`TRAIN`, `TEST`, `OUT`,
`LAYERS`, `MAX_POINTS`), поэтому одна и та же команда работает и на своей
разметке, и на перенесённой:

```
TRAIN=work/graphs_dmasif_train_ply TEST=work/graphs_dmasif_test_ply \
  OUT=logs/main_bce_ply bash scripts/run_main_bce.sh
```

## Абляции

| скрипт | ось |
|---|---|
| `scripts/run_experiments.sh` | все оси статьи на 13 входах (`STAGE=main/depth/feats/aug/loss/rot/focal/full`) |
| `scripts/run_depth_bce.sh` | число слоёв 6/10/12 (14 входов, старая схема) |
| `scripts/run_wbce.sh` | вес положительного класса 2/3/авто (14 входов) |
| `scripts/run_abl_bce.sh` | признаки patch / elem / chem / verts / edges (14 входов) |
| `scripts/run_aug_axis.sh` | поворот и шум нормалей 0 / 0.05 / 0.10 (14 входов) |
| `scripts/run_relabel_ply.sh` | перенос меток с `.ply` |

Все оси идут на укороченной процедуре: `--train_limit 2000` → 1673 train /
186 val, 20 эпох, `patience 99`, seed 42. Абсолютные значения там ниже, чем
на полной базе; сравнивать конфигурации между собой.

## Протоколы оценки

- **P1, по умолчанию** — все точки теста, ROC-AUC и PR-AUC по объединённому
  множеству.
- **1:1** — балансировка негативов, только по отдельному запросу.
- **Остаточный уровень** — max по точкам остатка (DeepPPISP, сравнение с
  PSMa/dMaSIF).

Порог — по MCC на валидации, фиксируется на тесте. Тест не участвует в
выборе конфигураций и эпохи.

## Воспроизведение таблиц статьи

Все оси — одним скриптом `scripts/run_experiments.sh`. Он работает на готовых
графах, подставляет химию остатка и выбрасывает столбец H, то есть даёт
13 входов, как в статье:

```
nohup env GPU=0 STAGE=main bash scripts/run_experiments.sh > logs/wave_main.log 2>&1 </dev/null &
```

| таблица | стадия | что считается |
|---|---|---|
| `tab:dmasif` | `STAGE=main`, `STAGE=rot` | L=8 и L=12 на полной базе; L=12 с поворотом |
| `tab:feats` | `STAGE=feats` | контроль и абляции `norm patch elem chem edges verts` |
| `tab:depth` | `STAGE=depth` | L=6/10/12; L=8 берётся из контроля |
| `tab:loss` | `STAGE=loss` | `hard h=2` и `focal`; BCE — контроль |
| `tab:aug` | `STAGE=aug` | поворот на укороченной процедуре |
| `tab:deepppisp` | `scripts/run_deepppisp_bce.sh` | DeepPPISP, L=8, база `deepppips_v2sets_hatmoff` |
| `tab:graph` | `build_uniform3.sh` на сервере | однородный граф 3 Å |

Контроль один — `nc_feats_none` (L=8, BCE, без аугментации, укороченная
процедура): он же служит строкой L=8 в оси глубины и строкой BCE в оси
потерь, поэтому отдельно не повторяется. Готовые конфигурации скрипт
пропускает по наличию `results.json`.

Скрипты `run_abl_bce.sh`, `run_depth_bce.sh`, `run_wbce.sh` и
`run_aug_axis.sh` — прежняя серия: 14 входов с атомной химией. Она
воспроизводит числа, помеченные в статье как устаревшие; для текущих
результатов используйте `run_experiments.sh`.

## Данные

Структуры — PDB, эталонные `.ply` — из наборов dMaSIF/MaSIF. Перед
публикацией проверьте условия использования исходных данных.
