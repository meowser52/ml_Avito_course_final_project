# Прогноз клика по рекомендации Авито

Комплект применения **исходных весов автора**, без переобучения. Рецепт commit
`5a29cb0` сохранён, кроме рефита на train+val: XGBoost + TabM + DCN-v2, по три сида,
прежние признаки, KNN, split, параметры и калибровка.

**Метки val и test в признаки не попадают.** Одни и те же девять моделей, обученных
на train, дают прогнозы и для val, и для test; статистики по меткам в их признаках
считаются только по train. Рефит на train+val, который брал метки val в признаки test,
удалён; test-прогнозы взяты у тех же моделей, переобучение не понадобилось. Прогнозы
val не изменились. Строки val/test без их `clicked` в признаках используются, и это
допущение стоит подтвердить у преподавателя: прошлые показы (`exposure`), похожесть на
уже показанное (`past_sim`) и доля устройств, смотревших объявление (`item_history_share`),
учитывают строки строго раньше текущей минуты, для test — и строки val; блок `context`
(коды категорий, частые материалы и сезоны, относительная цена) построен по строкам и
каталогу всех выборок. Подробности — [CHANGES.md](docs/CHANGES.md).

**Веса лежат в [weights/](weights/README.md), упакованы и проверены.** Каждая из девяти
моделей, загруженная из файла на GPU, повторяет свои сохранённые прогнозы: XGBoost и TabM
без расхождения, DCN-v2 до 1.5e-7. Ансамбль из распакованного архива в свежем процессе на
CPU совпадает с CSV из `submission/` до 2.2e-7 при допуске 2e-6, то есть в пределах
допуска, но не побайтно. Архивы для `ctr.predict` содержат, кроме весов, замороженные
признаки и embeddings задания, поэтому передаются через разрешённое хранилище, не через
GitHub; SHA256 — в [инструкции](docs/AUTHOR_HANDOFF.md#передача-преподавателю), ссылки
добавим туда после загрузки.

| Материал | Где находится |
|---|---|
| EDA | [notebooks/01_eda.ipynb](notebooks/01_eda.ipynb) |
| Исследование и исторические абляции | [REPORT.md](REPORT.md), [results/summary.json](results/summary.json) |
| Прогнозы: val AUC ≈ 0.661622, test без меток val | [submission/](submission/) |
| Абляции состава ансамбля по сохранённым прогнозам девяти моделей | [results/delivery/model_ablations.json](results/delivery/model_ablations.json) |
| Что изменено, ошибки и ограничения | [docs/CHANGES.md](docs/CHANGES.md) |
| Веса девяти моделей и их SHA256 | [weights/](weights/README.md) |
| Сборка архивов для `ctr.predict`, ссылки и SHA256 | [docs/AUTHOR_HANDOFF.md](docs/AUTHOR_HANDOFF.md) |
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
```

Можно использовать любую другую папку: её путь передаётся через `--data-dir`.
Доступ к Google Drive должен быть у участника, который скачивает файлы.
`.gitignore` не блокирует скачивание, загрузку на сервер или чтение данных;
он лишь предотвращает их случайное включение в Git-коммит. Датасет не нужно
загружать в GitHub: это прямо запрещено заданием.

Для другого агента подготовлена [пошаговая инструкция](docs/AGENT_HANDOFF.md).
Веса и конфиги девяти моделей опубликованы в [weights/](weights/README.md), а архив
нашего упаковщика с производными данными передаётся через хранилище задания.

## Автору: собрать комплект без обучения

Из корня репозитория, Python 3.11 и зависимости из `requirements.txt`, на машине с GPU:

```bash
uv venv .venv --python 3.11
uv pip install --python .venv/bin/python -r requirements.txt
DEVICE=cuda PYTHON_BIN=.venv/bin/python bash scripts/package_author.sh /path/to/data /path/to/original/work artifacts/original
```

XGBoost-модели обучались на GPU, и сверка каждой с её сохранёнными прогнозами
(допуск 1e-7) проходит только при восстановлении на GPU. На CPU прогнозы XGBoost
расходятся с GPU до 2e-6 — это численный шум, а не ошибка весов; готовый архив
применяется и на CPU. Третий аргумент — путь к новому каталогу: если каталог уже
существует, скрипт остановится и ничего не перезапишет.

Нужен **исходный `work` автора**: checkpoints, JSON-конфиги, сохранённые прогнозы,
кэш исходных признаков и подготовленные таблицы. Это состояние применения модели,
а не необходимость обучить её снова. Подробный список и вариант восстановления
утраченного кэша — в инструкции автору. Файлы исправленного локального переобучения
из другой ветки сюда не подходят.

Команда проверит восстановление весов, сверит CSV из отдельного процесса с
`submission/`, посчитает абляции состава ансамбля, создаст архивы и SHA256. `READY.txt` появляется
только после успешного окончания. При несовпадении прогнозов публикация комплекта
прерывается; подменять проверку отключением допуска нельзя.

## Преподавателю: получить прогнозы из готового архива

Архивы применяются кодом этой ветки, `submission/original-weights`: в более ранних
версиях нет правила для новых категорий XGBoost, и 134 строки val и 188 test
разошлись бы. Нужны Python 3.11 и [uv](https://docs.astral.sh/uv/), GPU не нужен.
На macOS XGBoost требует OpenMP из Homebrew: `brew install libomp`.

```bash
git clone -b submission/original-weights https://github.com/meowser52/ml_Avito_course_final_project.git
cd ml_Avito_course_final_project
uv venv .venv --python 3.11
uv pip install --python .venv/bin/python -r requirements.txt
shasum -a 256 /path/to/final-test.tar.gz
mkdir -p artifacts
tar -xzf /path/to/final-test.tar.gz -C artifacts
.venv/bin/python -m ctr.predict --bundle artifacts/final-test --out predictions.csv --reference submission/sample_submission.csv
```

SHA256 сверяется с таблицей в [инструкции](docs/AUTHOR_HANDOFF.md#передача-преподавателю)
(на Linux — `sha256sum`). Архив распаковывается в `artifacts/final-test/`; эта папка
в Git не попадает. Ключ `--reference` необязателен: он сверяет прогнозы с CSV из
`submission/` и завершает запуск ошибкой при расхождении больше 2e-6.

Прогнозы val — так же, из `final-val.tar.gz`. `evaluate.py` из задания читает
`val_predictions.csv` из своей папки, поэтому кладём CSV туда; пример из задания
при этом перезаписывается:

```bash
mkdir -p artifacts
tar -xzf /path/to/final-val.tar.gz -C artifacts
.venv/bin/python -m ctr.predict --bundle artifacts/final-val --out /path/to/dataset/val_predictions.csv
.venv/bin/python /path/to/dataset/evaluate.py
```

`evaluate.py` выведет около 0.661622.

Для `ctr.predict` обучение, исходные parquet и сохранённые `.npy` прогнозов не нужны;
`evaluate.py` берёт метки из `val.parquet` в папке задания. Архив содержит веса (те же
файлы, что в [weights/](weights/README.md)) и замороженные входы именно официальных val
или test. Это не сервис для новых объявлений.
В архивах есть производные данные задания: передавайте их преподавателю через
разрешённое хранилище, **не публикуйте их в GitHub**. Ссылки на архивы автор добавляет
в [инструкцию](docs/AUTHOR_HANDOFF.md#передача-преподавателю), SHA256 уже там.

Полный сценарий обучения с нуля — `scripts/reproduce.sh` (исходный, без шага рефита
на train+val); описание версии `5a29cb0` — [здесь](docs/ORIGINAL_README.md). Для сдачи
с готовыми весами запускать этот сценарий не требуется. Имена и вклад трёх участников
в презентации остаются шаблоном по запросу.
