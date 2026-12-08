# Веса итогового ансамбля

Девять моделей режима `train` из рецепта `5a29cb0`: XGBoost, TabM и DCN-v2, сиды 42, 1
и 2. Именно они дают прогнозы и val, и test в [`submission/`](../submission/). Модели
рефита на train+val (он удалён из рецепта) сюда не входят: их признаки для test
считались по меткам val ([CHANGES.md](../docs/CHANGES.md)).

| Папки | Файлы |
|---|---|
| `x_xgb`, `x_xgb_seed1`, `x_xgb_seed2` | `model.xgb.json`, `categories.npz`, `result.json` |
| `x_tabm`, `x_tabm_seed1`, `x_tabm_seed2` | `model.pt`, `result.json` |
| `x_dcn`, `x_dcn_seed1`, `x_dcn_seed2` | `model.pt`, `result.json` |

**Происхождение.** Файлы скопированы из `models/<run>/` проверенных архивов `final-val`
и `final-test` ([что проверено](../docs/CHANGES.md#что-проверено)): в обоих архивах они
одинаковы, а их SHA256 совпадают с записанными в `manifest.json`. `result.json` —
исходный `results/runs/train/<run>/result.json` и два ключа от упаковщика
`ctr.package_original`: `model_config`, который читает `load_model`, и пустой у всех
девяти список исключённых признаков `drop`. У XGBoost в `model_config` записан лимит
`num_rounds: 3000` по умолчанию, а обучение шло с лимитом 6000 (`_TUNED_XGB` в
`ctr/experiments.py`); ранняя остановка сработала раньше обоих лимитов, так что на
загрузку и прогноз это не влияет. Сверка контрольных сумм (на Linux —
`sha256sum -c SHA256SUMS`):

```bash
cd weights && shasum -a 256 -c SHA256SUMS
```

**Загрузка одной модели** из корня репозитория, после установки `requirements.txt`:

```python
import json
from pathlib import Path
from ctr.models.loading import load_model

run = Path("weights/x_xgb")
model = load_model(run, json.loads((run / "result.json").read_text()), device="cpu")
```

Для прогноза моделям нужны ещё признаки, построенные по данным задания, а DCN-v2 — и
item embeddings задания. Поэтому прогнозы val и test получают командой `ctr.infer`: она
считает признаки из parquet-файлов задания и применяет все девять моделей
([README](../README.md#преподавателю-прогнозы-из-датасета-и-весов)); коэффициенты
калибровки ансамбля — `platt` в [`submission/submission.json`](../submission/submission.json).
XGBoost обучался на GPU: на CPU его прогнозы отличаются от сохранённых до 2e-6.

**Что внутри.** Строк, меток и item embeddings датасета здесь нет. У XGBoost кроме
деревьев сохранены коды категорий, встреченные в train (`categories.npz`). В `model.pt`
TabM/DCN кроме параметров сети лежит состояние препроцессинга, подогнанное на train:
коды категорий, встреченные не реже 10 (TabM) или 20 (DCN-v2) раз, границы квантильных
интервалов числовых признаков (крайние — минимум и максимум по train) и позиции 28 934
объявлений в `item_embeddings.parquet`, встреченных в train не реже пяти раз (при
`use_id: false` модели их не используют). Сами коды — номера значений среди строк всех
выборок, как их считал прежний расчёт, поэтому пропуски в кодах `brand` и `materials` в
`categories.npz` приходятся на значения, встреченные только в val/test. Теперь блок
`context` нумерует значения по словарю train, а `ctr.infer` переводит эти номера в коды
моделей по `categories.npz`: там перечислены коды значений train по порядку, одинаковые у
всех трёх XGBoost. Перевод общий для всех девяти моделей; значение, которого нет в train,
остаётся для них неизвестным, как и раньше. Имена признаков содержат id значений
атрибутов `materials` и `season`. Метки val использовались для
ранней остановки: в `model.pt` записана история val AUC по шагам обучения, в
`result.json` — итоговый val AUC, в том числе по сегментам.

`model.pt` — файл `torch.save` с pickle внутри; `load_model` открывает его с
`weights_only=False`. Pickle ссылается только на объекты `torch`, `numpy`,
`collections.OrderedDict` и на `_codecs.encode` из стандартной библиотеки. Открыть файл
без исполнения произвольного кода можно так:

```python
import numpy as np
import torch

allowed = [np._core.multiarray._reconstruct, np.ndarray, np.dtype,
           np.dtypes.Float32DType, np.dtypes.Int32DType, np.dtypes.Int64DType]
with torch.serialization.safe_globals(allowed):
    saved = torch.load("weights/x_tabm/model.pt", map_location="cpu", weights_only=True)
```
