# Прогноз клика по рекомендации Авито

Комплект применения **исходных весов автора**, без переобучения. Рецепт commit
`5a29cb0` сохранён, кроме рефита на train+val и расчёта каталожных статистик:
XGBoost + TabM + DCN-v2, по три сида, те же признаки, KNN, split, параметры и калибровка.

**Признак строки опирается только на саму строку, историю просмотров, эмбеддинги и
строки строго раньше неё.** Метки val и test в признаки не попадают: одни и те же девять
моделей, обученных на train, дают прогнозы и для val, и для test, а статистики по меткам
считаются только по train. Прошлые показы (`exposure`), похожесть на уже показанное
(`past_sim`) и доля устройств, смотревших объявление (`item_history_share`), учитывают
строки строго раньше текущей минуты. Относительная цена и центры эмбеддингов по
категориям считаются по объявлениям из истории и из строк более ранних блоков времени:
день 0 train, день 1 train, val, test. Словари категорий, частые материалы и сезоны
подогнаны на train, как и сами модели. Подробности, тесты и ограничения — в
[CHANGES.md](docs/CHANGES.md#признаки-без-будущих-строк--исправлено-8-декабря).

**Прогнозы считаются одной командой из датасета задания и весов из
[weights/](weights/README.md)**: без обучения, без авторского `work/` и без архивов.
Коды категорий команда переводит в нумерацию, на которой обучались модели. С новыми
признаками val AUC 0.661607, с прежними был 0.661622. Сами модели обучены на
train-признаках прежнего расчёта; что из этого следует, описано в
[CHANGES.md](docs/CHANGES.md#признаки-без-будущих-строк--исправлено-8-декабря).

| Материал | Где находится |
|---|---|
| EDA | [notebooks/01_eda.ipynb](notebooks/01_eda.ipynb) |
| Исследование и исторические абляции | [REPORT.md](REPORT.md), [results/summary.json](results/summary.json) |
| Прогнозы: val AUC 0.661607; в признаках нет меток val/test и будущих строк | [submission/](submission/) |
| Запуск из датасета и весов: время, память, AUC | [results/delivery/infer.json](results/delivery/infer.json) |
| Тест на отсутствие зависимости от будущего, реальные данные | [results/lookahead_test.txt](results/lookahead_test.txt) |
| Абляции состава ансамбля по сохранённым прогнозам девяти моделей | [results/delivery/model_ablations.json](results/delivery/model_ablations.json) |
| Что изменено, ошибки и ограничения | [docs/CHANGES.md](docs/CHANGES.md) |
| Веса девяти моделей и их SHA256 | [weights/](weights/README.md) |
| Презентация, 10 слайдов | [Скачать PPTX](presentation/avito_project.pptx), [описание](presentation/README.md) |
| Аудит и отрицательные результаты | [results/audit/README.md](results/audit/README.md) |
| Текущий статус проверок | [results/delivery/status.json](results/delivery/status.json) |

## Где разместить датасет

Скачать файлы из [папки задания](https://drive.google.com/drive/folders/1ZOZAhZCNpSrx6udru901KlXPEgcYKvbC)
на свой компьютер или рабочий сервер и распаковать, например, так:

```text
data/
  train.parquet
  val.parquet
  test.parquet
  item_embeddings.parquet
  val_predictions.csv
  sample_submission.csv
  evaluate.py
```

Шаблоны `val_predictions.csv` и `sample_submission.csv` задают порядок строк в
прогнозах. Можно использовать любую другую папку: её путь передаётся через `--data-dir`.
Доступ к Google Drive должен быть у участника, который скачивает файлы.
`.gitignore` не блокирует скачивание, загрузку на сервер или чтение данных;
он лишь предотвращает их случайное включение в Git-коммит. Датасет не нужно
загружать в GitHub: это прямо запрещено заданием.

## Преподавателю: прогнозы из датасета и весов

Нужны Python 3.11, [uv](https://docs.astral.sh/uv/) и около 10 ГБ оперативной памяти;
GPU не нужен. На macOS XGBoost требует OpenMP из Homebrew: `brew install libomp`.

```bash
git clone -b submission/original-weights https://github.com/meowser52/ml_Avito_course_final_project.git
cd ml_Avito_course_final_project
uv venv .venv --python 3.11
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python -m ctr.infer --data-dir /path/to/data --out predictions
```

Команда ничего не обучает и пишет только в папку `--out`:

1. сверяет веса с `weights/SHA256SUMS`;
2. строит таблицы во временной папке, которая удаляется в конце;
3. считает семь блоков признаков для строк val и test;
4. применяет девять моделей из `weights/`, усредняет логиты (сначала сиды, затем три
   семейства с равными весами) и калибрует коэффициентами `platt` из
   [`submission/submission.json`](submission/submission.json);
5. пишет в `predictions/` файлы `val_predictions.csv` и `sample_submission.csv` в порядке
   строк шаблонов и `infer.json`: val AUC ансамбля и каждой модели, средние вероятности,
   SHA256 входов, версии библиотек и время.

Метки строк val команда обнуляет до расчёта признаков: если они есть в `val.parquet`, по
ним считается только AUC в `infer.json`, а без них команда тоже работает. Проверка
8 декабря на CPU Apple M5 Pro (15 ядер, 24 ГБ): команда запускалась из пустой папки
(`PYTHONPATH` указывал на клон) без `--work-dir` и заняла 267 с, максимальный RSS
8.4 ГБ; папка осталась пустой, в `predictions/` три файла, val AUC 0.661607
([infer.json](results/delivery/infer.json)). CSV в [`submission/`](submission/) — вывод
этой команды, в [`submission/mlp/`](submission/mlp/) — её же с
`--calibration submission/mlp/submission.json` (малый ансамбль, val AUC 0.661141).

AUC на val можно проверить и скриптом задания. `evaluate.py` читает
`val_predictions.csv` из своей папки, поэтому кладём CSV туда; пример из задания при
этом перезаписывается:

```bash
cp predictions/val_predictions.csv /path/to/data/val_predictions.csv
.venv/bin/python /path/to/data/evaluate.py
```

`evaluate.py` выведет около 0.661607. Другие ключи: `--splits test` считает только test
(признаки его строк те же, вероятности совпадают до 1e-7), `--work-dir` сохраняет таблицы
и признаки в новую или пустую папку, `--device cuda` переносит модели на GPU.

## Прежний путь через архивы

Архивы `final-val.tar.gz` и `final-test.tar.gz` для `ctr.predict` больше не нужны и не
передаются. Они содержат замороженные признаки прежнего расчёта (по каталогу всех
выборок) и воспроизводят прежние CSV с val AUC 0.661622, commit `1a72f09`. Как они
собирались, описано в [инструкции автору](docs/AUTHOR_HANDOFF.md).

Полный сценарий обучения с нуля — `scripts/reproduce.sh` (исходный, без шага рефита
на train+val); описание версии `5a29cb0` — [здесь](docs/ORIGINAL_README.md). Для сдачи
с готовыми весами запускать этот сценарий не требуется. Имена и вклад трёх участников
в презентации остаются шаблоном по запросу.
