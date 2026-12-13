# Какие числа статьи откуда взяты

Сопоставление таблиц `main_ru.tex` с прогонами и командами. Числа — из
`results.json`/логов соответствующих каталогов `logs/`.

## Таблица сравнения на базе dMaSIF (`tab:dmasif`)

359 цепей, все точки (P1), наша разметка, порог по валидации.

| строка | прогон | команда | ROC / PR / F1 / MCC |
|---|---|---|---|
| dMaSIF-site | воспроизведение опубликованного чекпоинта | см. `docs/PIPELINE.md`, раздел «Эталон» | 0.8549 / 0.4835 / 0.4115 / 0.3721 |
| SES-GNN, BCE | `logs/main_bce` | `scripts/run_main_bce.sh` | 0.8418 / 0.4768 / 0.4815 / 0.4160 |
| SES-GNN, hard h=2 | `logs/main_v2` | `python train_ses_gnn.py --loss hard --hard_ratio 2.0 ...` | 0.8441 / 0.4813 / 0.4702 / 0.4144 |
| SES-GNN, BCE, L=12 | `logs/main_bce_L12`, эпоха 43 | `LAYERS=12 bash scripts/run_main_bce.sh` (продолжение — `run_main_bce_resume.sh`) | 0.8474 / 0.4804 / 0.4855 / 0.4175 |

Прогон `L=12` завершён: ранняя остановка на 58-й эпохе, лучшая — 43-я.
Порог 0.305, выбран по MCC на валидации.

## Глубина (`tab:depth`)

Укороченная процедура: 1673 train / 186 val, 20 эпох, `patience 99`, seed 42.

| строка | прогон |
|---|---|
| hard h=2, L=6/8/10/12 | `logs/hp_L6`, `hp_L8`, `hp_L10`, `hp_L12` |
| BCE, L=6/8/10/12 | `logs/hpL6_bce`, `hard0`, `hpL10_bce`, `hpL12_bce` |

Команда для новых точек: `LAYERS_LIST="6 10 12" bash scripts/run_depth_bce.sh`.

## Ширина (`tab:width`)

`logs/hp_H16`, `hp_H48`, `hp_H64`, контроль `hp_L8` (hidden 32).

## Функция потерь (`tab:loss`)

| строка | прогон |
|---|---|
| hard h=0.25 / 0.5 / 2 / 3 / 4 | `logs/v4_hard025`, `v4_hard05`, `hard0`(h=2 по факту), `hard3`, `hard4` |
| BCE (h→∞) | `logs/hard0` |
| BCE, w+=2 / w+=3 / авто | `logs/wbce_pw2`, `wbce_pw3`, `wbce_pwauto` |
| focal | `logs/v4_focal` |

Команда: `scripts/run_wbce.sh` (веса), `scripts/run_abl_bce.sh` (BCE-ветка).

## Абляции признаков (`tab:feats`) и графа (`tab:graph`)

`scripts/run_abl_bce.sh`, конфигурации `none patch elem chem verts edges`;
каталоги `logs/abl_bce_<conf>`. Все значения — на укороченной процедуре.

Измерено на сервере (GPU0, одна серия, 2026-12-12):

| конфигурация | val ROC / PR | тест ROC / PR (все точки) |
|---|---|---|
| `none` | 0.8530 / 0.5705 | 0.8215 / 0.4382 |
| `chem` | 0.8527 / 0.5732 | 0.8129 / 0.4216 |
| `elem` | 0.8404 / 0.5476 | 0.7183 / 0.2469 |
| `edges` | 0.8256 / 0.5054 | 0.5777 / 0.1370 |
| `patch` | 0.8343 / 0.5315 | 0.7938 / 0.3980 |
| `newchem` (остаточные признаки вместо атомных) | 0.8603 / 0.5833 | 0.8458 / 0.4730 |
| `verts` | 0.7280 / 0.3735 | 0.5275 / 0.1203 |

`patch` — главная проверка новизны: без типа фрагмента SES PR падает
0.5705→0.5315 (валидация, −0.0390) и 0.4382→0.3980 (тест, −0.0402).
Локальная серия дала −0.0448 (0.5284 против 0.5732) — направление и
величина воспроизвелись.

Каталог новых остаточных признаков (`build_newchem.py`, `--chem_dir`):
`X:\Chem-new\processed\newchem` — 3362 файла `{feat: (num_residues, 2)}`,
KD/4.5 и заряд остатка; на сервере — `/home/polovnikov/ses/processed/newchem`.
Абляция `newchem`: `logs/abl_bce_newchem` (20 эпох, лучшая 20-я, порог 0.305),
конфиг `ablate=none` + `chem_dir`, BCE. Результат: val 0.8603 / 0.5833,
тест 0.8458 / 0.4730, остатки 0.7561 / 0.6724.

`tab:graph` — не запускалась, все значения `\tbd`.

## Глубина на полной базе и аугментация (`tab:aug` + текст)

| прогон | команда | val ROC / PR |
|---|---|---|
| `logs/main_bce_L12` (без аугментации) | `LAYERS=12 bash scripts/run_main_bce.sh` | 0.8573 / 0.5738 (ep43) |
| `logs/main_bce_L12_aug` (поворот) | `LAYERS=12 ROTATE=1 bash scripts/run_main_bce.sh` | 0.8552 / 0.5726 (ep37) |

`main_bce_L12_aug` прерван на 42-й эпохе: `results.json` нет, тест не
оценён. Оценка чекпоинта:
`RUN=logs/main_bce_L12_aug LAYERS=12 bash scripts/run_eval_ckpt.sh`.

## Согласованность разметки (`tab:agree`)

Не обучение: сравнение нашей разметки с `.ply` dMaSIF. Скрипт —
`ses/label_viz/viz_labels_v2.py` и вспомогательные из `ses/label_viz/`;
подробности в `ses/label_viz/REPORT.md`.

## Бенчмарк DeepPPISP (`tab:deepppisp`)

219 / 39 / 164, уровень остатков, агрегация max.

| строка | прогон | команда |
|---|---|---|
| SES-GNN | `logs/deepppisp_bce_L8` | `bash scripts/run_deepppisp_bce.sh` |
| SES-GNN + аугментация (в тексте) | `logs/deepppisp_bce_L8_aug` | `ROTATE=1 NOISE=0.05 OUT_SUFFIX=_aug bash scripts/run_deepppisp_bce.sh` |
| PSMa, dMaSIF-control | опубликованные значения | — |

## Ось аугментации (в работе)

`scripts/run_aug_axis.sh`: поворот вкл/выкл × шум 0 / 0.05 / 0.10 на
укороченной процедуре; контроль (выкл, 0) — `logs/hard0` = 0.5705 / 0.8530.

## Шум и порог значимости

Разброс между запусками с тем же seed — 0.002 по PR-AUC на валидации.
Сдвиги меньше 0.005 в статьe трактуются как шум. Все сравнения на одном
seed, поэтому формулировки в тексте осторожные.
