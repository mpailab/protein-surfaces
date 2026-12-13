# Что за какой файл

## Код (корень репозитория)

| файл | роль |
|---|---|
| `preprocess_single_chain_v2.py` | строит SES для одной цепи (аналитический сэмплер) |
| `build_newchem.py` | заряд и гидрофобность остатка (Kyte-Doolittle): нативные столбцы 11-12 в 13-мерной схеме, подстановка в 12-13 для старых 14-мерных графов |
| `build_graphs.py` | добавляет мультимасштабные рёбра (0–2 / 2–4 / 4–8 Å) |
| `label_surface_masif.py` | наша разметка по правилу MaSIF (`tau = 1.0 Å`, согласование нормалей) |
| `attach_deepppips_labels.py` | привязывает остаточные метки DeepPPISP к графам |
| `build_sets.py` | раскладывает графы по `train/val/test` |
| `relabel_from_ply.py` | переносит метку с эталонного `.ply` на наши точки (копии графов) |
| `train_ses_gnn.py` | **единственный тренер**: BCE/focal/hard, `--pos_weight`, `--rotate`, `--normal_noise`, `--ablate`, `--resume` |
| `eval_checkpoints.py` | **оценщик**: грузит модель из тренера, считает val и тест по всем точкам |
| `train_deepppips_fixed.py` | тренер DeepPPISP с pre-LN и аугментацией |
| `check_edges.py`, `check_dataset.py` | быстрые проверки данных |

## Скрипты (`scripts/`)

| скрипт | что делает |
|---|---|
| `run_main_bce.sh` | базовый прогон: BCE, 8 слоёв, полная база; `TRAIN/TEST/OUT/LAYERS/MAX_POINTS` — env |
| `run_main_bce_resume.sh` | продолжение прерванного прогона с последнего чекпоинта |
| `run_eval_ckpt.sh` | оценка лучшего чекпоинта (`RUN`, `LAYERS`, `impl=v2`) |
| `run_depth_bce.sh` | ось глубины при BCE (6/10/12) |
| `run_wbce.sh` | вес положительного класса (2, 3, авто) |
| `run_abl_bce.sh` | абляции признаков: patch / elem / chem / verts / edges |
| `run_aug_axis.sh` | аугментация: поворот × шум 0 / 0.05 / 0.10 |
| `run_deepppisp_bce.sh` | бенчмарк DeepPPISP, BCE; `ROTATE=1 NOISE=0.05` — аугментация |
| `run_relabel_ply.sh` | переразметка базы по `.ply` в отдельные каталоги `*_ply` |

## Что где искать в статье

`docs/ARTICLE_NUMBERS.md` — таблица «число → прогон → команда».
`docs/PIPELINE.md` — порядок сборки данных.
`docs/DATA_FORMAT.md` — формат `.pt` и `.ply`.
`docs/PITFALLS.md` — pre-LN/post-LN, падения, пороги, частые ошибки.
