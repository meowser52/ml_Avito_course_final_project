# Прогноз клика по рекомендации Авито

Комплект применения девяти моделей рецепта commit `5a29cb0`: XGBoost + TabM + DCN-v2, по
три сида. **8 декабря модели переобучены на признаках без будущих строк.** Рецепт сохранён,
кроме рефита на train+val, расчёта каталожных статистик и prior по меткам: те же признаки,
KNN, split, параметры, сиды и калибровка Platt. Исходные веса автора — в commit `5f8ed0a`.

**Признак строки опирается только на саму строку, историю просмотров, эмбеддинги и
строки строго раньше неё.** Метки val и test в признаки не попадают: одни и те же девять
моделей, обученных на train, дают прогнозы и для val, и для test, а статистики по меткам
считаются только по train. Верх prior у CTR-признаков блока `labels` — по правилу Лапласа
из меток строго более ранних часов, без константы, посчитанной по всем меткам train; KNN
сглаживает к CTR размеченных строк строго более ранних часов. Прошлые показы (`exposure`),
похожесть на уже показанное
(`past_sim`) и доля устройств, смотревших объявление (`item_history_share`), учитывают
строки строго раньше текущей минуты. Относительная цена и центры эмбеддингов по
категориям считаются по объявлениям из истории и из строк более ранних блоков времени:
день 0 train, день 1 train, val, test. Словари категорий, частые материалы и сезоны
подогнаны на train, как и сами модели. Подробности, тесты и ограничения — в
[CHANGES.md](docs/CHANGES.md#признаки-без-будущих-строк--исправлено-8-декабря).

**Прогнозы считаются одной командой из датасета задания и весов из
[weights/](weights/README.md)**: без обучения, без авторского `work/` и без архивов. Веса
обучены тем же кодом признаков, что выполняет команда, без двух проверок, которые на
данных задания не срабатывают (поле `code` в [retrain.json](results/delivery/retrain.json)).
Val AUC ансамбля 0.661476; у
исходных весов было 0.661622 на прежних признаках и 0.661607 на новых
([переобучение](docs/CHANGES.md#переобучение-на-признаках-без-будущих-строк--8-декабря)).

| Материал | Где находится |
|---|---|
| EDA | [notebooks/01_eda.ipynb](notebooks/01_eda.ipynb) |
| Исследование и исторические абляции | [REPORT.md](REPORT.md), [results/summary.json](results/summary.json) |
| Прогнозы: val AUC 0.661476; в признаках нет меток val/test и будущих строк | [submission/](submission/) |
| Запуск из датасета и весов: время, память, AUC | [results/delivery/infer.json](results/delivery/infer.json) |
| Переобучение: AUC моделей до и после, время, сверка весов | [results/delivery/retrain.json](results/delivery/retrain.json) |
| Тест на отсутствие зависимости от будущего, реальные данные | [results/lookahead_test.txt](results/lookahead_test.txt) |
| Абляции состава ансамбля по сохранённым прогнозам девяти моделей | [results/delivery/model_ablations.json](results/delivery/model_ablations.json) |
| Что изменено, ошибки и ограничения | [docs/CHANGES.md](docs/CHANGES.md) |
| Веса девяти моделей и их SHA256 | [weights/](weights/README.md) |
| Презентация, 10 слайдов | [Скачать PPTX](presentation/avito_project.pptx), [PDF](presentation/avito_project.pdf), [описание](presentation/README.md) |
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
git clone https://github.com/meowser52/ml_Avito_course_final_project.git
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
(`PYTHONPATH` указывал на клон) без `--work-dir` и заняла 250 с, максимальный RSS
10.2 ГБ; папка осталась пустой, в `predictions/` три файла, val AUC 0.661476
([infer.json](results/delivery/infer.json)). CSV в [`submission/`](submission/) — вывод
этой команды, в [`submission/mlp/`](submission/mlp/) — её же с
`--calibration submission/mlp/submission.json` (малый ансамбль, val AUC 0.661076).
На другой машине CSV могут не совпасть с этими побайтно: на GPU-сервере признаки
вышли с другим округлением float32, а у 8–72 из 400 000 строк val и test, в зависимости
от столбца, признаки KNN посчитаны по другим соседям. На GPU-сервере, где обучались
модели, те же веса дали val AUC 0.661478 ([подробнее](docs/CHANGES.md#переобучение-на-признаках-без-будущих-строк--8-декабря)).

AUC на val можно проверить и скриптом задания. `evaluate.py` читает
`val_predictions.csv` из своей папки, поэтому кладём CSV туда; пример из задания при
этом перезаписывается:

```bash
cp predictions/val_predictions.csv /path/to/data/val_predictions.csv
.venv/bin/python /path/to/data/evaluate.py
```

`evaluate.py` выведет около 0.661476. Другие ключи: `--splits test` считает только test
(признаки его строк те же, вероятности совпадают до 1e-7), `--work-dir` сохраняет таблицы
и признаки в новую или пустую папку, `--device cuda` переносит модели на GPU.

## Прежний путь через архивы

Архивы `final-val.tar.gz` и `final-test.tar.gz` для `ctr.predict` больше не нужны и не
передаются. Они содержат замороженные признаки прежнего расчёта (по каталогу всех
выборок) и исходные веса автора и воспроизводят прежние CSV с val AUC 0.661622, commit
`1a72f09`. Как они
собирались, описано в [инструкции автору](docs/AUTHOR_HANDOFF.md).

Полный сценарий обучения с нуля — `scripts/reproduce.sh` (исходный, без шага рефита
на train+val); описание версии `5a29cb0` — [здесь](docs/ORIGINAL_README.md). Веса в
`weights/` получены его этапом 7 ([переобучение](docs/CHANGES.md#переобучение-на-признаках-без-будущих-строк--8-декабря)). Для сдачи с готовыми весами
запускать этот сценарий не требуется.

## Команда

Артем Шарипов отвечает за данные, EDA, временное разбиение и проверку доступности признаков.

Смирнов Евгений отвечает за признаки, классические модели, абляции и анализ ошибок.

Алина Мансурова отвечает за нейросети, итоговый ансамбль, калибровку, веса и прогнозы.

Имена и согласованный вклад участников указаны в [презентации](presentation/avito_project.pptx).
