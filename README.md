# Клик по рекомендации на главной Авито

Прогноз P(click) для показа объявления, метрика — ROC-AUC по всем строкам.
Ход работы, выводы по этапам и мотивировки — в [REPORT.md](REPORT.md), графики EDA —
в [notebooks/01_eda.ipynb](notebooks/01_eda.ipynb).

## Результат

| Модель | val ROC-AUC |
|---|---|
| MVP: XGBoost без эмбеддингов | 0.6586 |
| MLP: XGBoost + DCN-v2 | 0.6611 |
| **Итоговая посылка:** XGBoost + TabM + DCN-v2, по 3 сида | **0.6615** |

Посылка — в [submission/](submission/): `val_predictions.csv` и `sample_submission.csv` в формате задания
(`evaluate.py` на val даёт 0.6615), предсказания MLP — в `submission/mlp/`. Данные задания в репозиторий
не входят.

## Запуск

Для прогнозов из готовых весов GPU не нужен. Для полного обучения нужна Linux-машина с CUDA.
`/path/to/dataset` — папка задания (parquet-файлы и CSV-шаблоны). Из корня репозитория:

```bash
uv venv .venv --python 3.11 && uv pip install --python .venv/bin/python -r requirements.txt
```

Прогнозы из готовых [весов](weights/README.md), без обучения:

```bash
.venv/bin/python -m ctr.infer --data-dir /path/to/dataset --out predictions
```

В `predictions/` появятся `val_predictions.csv`, `sample_submission.csv` и `infer.json` с метриками
и параметрами запуска. Для val и test используются одни и те же модели, обученные на train.

Всё с нуля (таблицы → признаки → проверка на будущее → эксперименты → обучение ансамбля → посылки → диагностика),
на одной GPU:

```bash
bash scripts/reproduce.sh /path/to/dataset
```

Один эксперимент:

```bash
.venv/bin/python -m ctr.data.prepare --data-dir /path/to/dataset
```

```bash
.venv/bin/python -m ctr.train --data-dir /path/to/dataset --exp g4_history
```

EDA-ноутбук берёт путь к данным из переменной `CTR_DATA_DIR`.

## Файлы

| Путь | Что внутри |
|---|---|
| `ctr/data/` | компактные таблицы: история хранится один раз на устройство |
| `ctr/features/` | блоки признаков, всё только из прошлого |
| `ctr/models/` | реестр моделей: логрег, XGBoost, CatBoost, LightGBM, нейросети |
| `ctr/experiments.py` | реестр экспериментов = гипотезы из отчёта |
| `ctr/train.py`, `submit.py` | обучение на train, калибровка, посылка |
| `ctr/infer.py` | прогнозы из датасета и готовых весов |
| `weights/` | веса девяти моделей и контрольные суммы |
| `ctr/tune.py`, `explain.py`, `benchmark.py` | тюнинг, объяснения, латентность |
| `tests/` | проверка на заглядывание в будущее и CPU-тесты логики |
| `scripts/` | полный прогон, парные сравнения, сегменты, замер утечки |
| `results/` | метрики запусков, парные бутстрэп-сравнения, объяснения |
| `submission/` | посылка и предсказания MLP |

## Заметки

- Признаки из будущего («это объявление покажут снова через минуту») дали бы val 0.740 вместо 0.659 у той же
  модели — они намеренно не используются.
- Исторический чистый прогон повторил XGBoost-MVP и DCN до 6-го знака, тюнингованный XGBoost — в пределах 0.0001
  ([лог](results/curves/clean_rerun.txt)).
