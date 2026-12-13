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
| SES-GNN, BCE, L=12 | `logs/main_bce_L12_newchem`, эпоха 35 | то же + `--chem_dir processed/newchem --drop_h_cols` | 0.8571 / 0.4979 / 0.5024 / 0.4374 |
| SES-GNN, BCE, L=12, rot | `logs/main_bce_L12_newchem_aug`, эпоха 37 | то же + `--rotate` | **0.8609 / 0.5055 / 0.5066 / 0.4422** |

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
| `none` (контроль, 13 входов, `logs/nc_feats_none`) | **0.8604 / 0.5818** | **0.8404 / 0.4699** |
| `none` (прежняя схема, 14 входов) \oldchem | 0.8530 / 0.5705 | 0.8215 / 0.4382 |
| `chem` | 0.8527 / 0.5732 | 0.8129 / 0.4216 |
| `elem` | 0.8404 / 0.5476 | 0.7183 / 0.2469 |
| `edges` | 0.8256 / 0.5054 | 0.5777 / 0.1370 |
| `patch` (13 входов, `logs/nc_feats_patch`) | **0.8455 / 0.5388** | **0.7886 / 0.3852** |
| `patch` (прежняя схема) \oldchem | 0.8343 / 0.5315 | 0.7938 / 0.3980 |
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

`tab:graph` — серия на однородном графе 3 Å (`logs/uniform3_L6..L12`),
построена из тех же точек `work/labeled_dmasif_*` через
`build_uniform3.sh` (`--no_multiscale --r_cutoff 3.0`). Рёбер на вершину
49.46 против 39.9, то есть +24 %; эпоха ~7 мин против ~5.5. PR-AUC на
валидации L=6/8/10/12: 0.4892 / 0.5054 / 0.5063 / 0.5152 против
0.5552 / 0.5705 / 0.5709 / 0.5752 у мультимасштабного. Стоимость:
средняя цепь 12.7 тыс. точек и 507 тыс. рёбер, 1673 цепи ≈ 0.85 млрд
рёбер за эпоху против ≈ 1.05 млрд у однородного.

## Глубина на полной базе и аугментация (`tab:aug` + текст)

| прогон | команда | val ROC / PR |
|---|---|---|
| `logs/main_bce_L12` (без аугментации) | `LAYERS=12 bash scripts/run_main_bce.sh` | 0.8573 / 0.5738 (ep43) |
| `logs/main_bce_L12_aug` (поворот) | `LAYERS=12 ROTATE=1 bash scripts/run_main_bce.sh` | 0.8562 / 0.5741 (ep46) |
| `logs/main_bce_L12_newchem` (новая химия) | + `--chem_dir … --drop_h_cols` | 0.8671 / 0.5912 (ep35) |
| `logs/main_bce_L12_newchem_aug` (новая химия + поворот) | то же + `ROTATE=1` | 0.8692 / 0.5896 (ep37) |

Тест (все точки, `test_point`): `main_bce_L12_newchem` — ROC 0.8571 /
PR 0.4979 / F1 0.5024 / MCC 0.4374; с поворотом — 0.8609 / 0.5055 /
0.5066 / 0.4422.

## DeepPPISP (`tab:deepppisp`)

База пересобрана текущей предобработкой (`processed/deepppips_v2sets_hatmoff`,
422 цепи, 219/39/164), подробности — §22 журнала.

| строка | прогон | команда | ACC / F1 / AUROC / AUPRC / MCC |
|---|---|---|---|
| SES-GNN (наша) | `logs/deepppisp_hatmoff_L8`, эпоха 29 | `bash scripts/run_deepppisp_hatmoff.sh` (только в `ses\server`) | 0.654 / 0.450 / 0.723 / 0.391 / 0.272 |

Порог 0.425 по MCC на валидации. Прогон с поворотом
(`deepppisp_hatmoff_L8_rot`, порог 0.470) даёт на остатках
AUROC 0.7400 / AUPRC 0.4088 / F1 0.4646 / MCC 0.2976, но валидация у него
ниже (0.3427 против 0.3474), поэтому в таблицу не включён.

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
