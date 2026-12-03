# H-LG5 — точная LightGBM h5 (`T3S2.R2`): гиперпараметры по хэшу

Выпуск: черновик R14 («НЕ ПРОВЕРЕН»). Расчёты и обучение не запускались; хэш пересчитан отдельным скриптом из стандартной библиотеки (`hashlib`, `json`) по записанной метаданным спецификации. Файл рядов (`*.parquet`) не открывался.

## Вердикт: ВОСПРОИЗВОДИМА

Роль exact в `docs/otchety/gl3v/FIX/FIX_h5.json` — `T3S2.R2` (М17 full, КЛ1, 0,6357; поле `m17_full_cal` = 0,63572). Хэши `params_sha` строк реестра `T3S2.R2` (dev) и `T3S2.R2.full` (full) пересчитаны побитно. Оговорка: в манифесте FIX поле `hp.params` вводит в заблуждение (раздел 4).

## 1. Чем сверен хэш

Функция проекта `models_v2/gl3v/t3s2/spec.py::params_sha(k, state, stage)` — чистое хэширование словаря: `sha256(json.dumps({id, stage, spec, names, retrain, h, seeds, base, card}, sort_keys=True, default=str))`. Спецификация `spec` берётся из `spec_of(state)`: спецификация `US.L4` (как записана в метаданные `data/regen/gl3v/U/Us.L4.h5.s{42,43,44}.json`, ключ `spec`; у трёх зёрен одинакова), в которой HP по годам 2017–2026 заменены HP шага 2022 (состояние `hp = common`). Состояние R2 — `{feat: null, trees: null, mcs: null, hp: common, retr: 2}` (то же в `T3S2.R2.h5.s42.json`, ключ `state`). Хэш карточки `S2_CARD.md` (с учётом имени файла) = `1ff0a23f…f85b` (совпадает со строкой `T3S2.CARD` реестра).

| Строка реестра `REESTR.csv` | Записанный `params_sha` | Пересчитанный |
|---|---|---|
| `T3S2.R2` (dev), строка 2833 | `9fe3a9a9dc09462f0bdf3664659743403ce3b201bd7a0cc68dafce8580d2e623` | совпал |
| `T3S2.R2.full`, строка 2898 | `5375775d3fa01f23dda2f48a80039bce0deeff84071cd28c02f24f5b3b2cd9a9` | совпал |

Те же значения записаны в `params_sha` метаданных рядов `data/regen/gl3v/T3/T3S2.R2.h5.s42.json` и `T3S2.R2.full.h5.s42.json`. Скрипт: `/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/2bb25ff7-e26b-4dc3-a02d-3176b8ab2a75/scratchpad/h.py` (вне репозитория; только чтение).

Что хэш НЕ покрывает: базовый файл `moex_volatility/models/lightgbm/params_h5.json` (его sha256 `7247b4f0…72ab` записан в манифесте FIX и совпал с файлом на диске), версию LightGBM (в метаданных ряда `4.6.0`), данные (`data_sha` метаданных `f40fe3fb…867d`) и код (`code_sha` `492331e3…4cba`). Код сверен чтением цепочки `t3s2/fit.py` → `t3/eng.py::_params`, `make_split` → `t3/core.py::make_params`.

## 2. Гиперпараметры точной версии (`T3S2.R2`)

Итоговые параметры `lgb.LGBMRegressor` каждого шага = `core.make_params(5, "gbdt", seed)` (база: `params_h5.json`) → `spec["hp"]` (пусто) → `spec["hp_by_year"][год]` (общие HP; одинаковы для всех лет 2017–2026) → `metric` не задан (по умолчанию l2).

| Параметр | Значение | Откуда |
|---|---|---|
| boosting_type | `gbdt` | `spec.boost` перекрывает `dart` из json |
| learning_rate | 0,02769771973560242 | hp_by_year (HP шага 2022 L4) |
| num_leaves | 8 | то же |
| min_child_samples | 43 | то же |
| colsample_bytree | 0,5278157918256439 | то же |
| subsample | 0,7582121057297435 | то же |
| subsample_freq | 1 | то же |
| reg_alpha | 0,09362030568149007 | то же |
| reg_lambda | 0,0037493167768524703 | то же |
| max_depth | 8 | база `params_h5.json` (не перекрыт) |
| min_split_gain | 0,039341459075108734 | база (не перекрыт) |
| n_estimators (потолок) | 634 | база; фактическое число деревьев задаёт ранняя остановка |
| random_state | зерно 42, 43, 44 | `make_params` |
| n_jobs | 1 | `make_params` |
| deterministic / force_row_wise | True / True | `make_params` |
| verbosity | −1 | база |

Прочее: ранняя остановка patience 50 (`core.PATIENCE`), метрика ES — l2 по ln-цели; цель `ln(y + 1e-10)`; прогноз `exp(·)`, нижняя обрезка 1e-10. Деление `split = "P"`, `esy = 2`: ES-блок — годы Y−2…Y−1 (t⁺ ≤ 31.12.(Y−1)), обучение — пары с t⁺ ≤ 31.12.(Y−3), блок ES в обучение не входит (№ 99). Переобучение раз в 2 года: модели шагов 2017, 2019, 2021 (dev) и 2021, 2023, 2025 (full-часть 2022–2025: год 2022 — модель 2021). Зёрна 42, 43, 44 (среднее по трём). Калибровка КЛ1 по закрытым парам (`kal.calc`). Признаки: 23 собственных — `rv_pit, rsv_pos, rsv_neg, rv_morning, rv_midday, rv_evening, volume, close, bv, jump, rskew, rkurt, rv_annualized, bv_annualized, jump_annualized, rv_d, rv_w, rv_2w, rv_m, rv_q, jump_lag1, jump_lag5, jump_lag22`.

Фактическое число деревьев (зерно 42, `T3S2.R2.h5.s42.json`, `T3S2.R2.full.h5.s42.json`): 2017–2018 — 230; 2019–2020 — 330; 2021 (и 2022) — 276; 2023–2024 — 131; 2025 — 332. Для зёрен 43, 44 метаданные не открывались.

## 3. Простая версия `UPR8.LG5.GF175` (по просьбе соседней карточки)

Хэш: строка реестра 5386 `params_sha` = `9440a8a3c252bdc0d973401199ff9c818138522c12726d76a4bf92bd8a21506e`. Пересчитан: `sha256(json.dumps(asdict(LCfg(n=175, train="fit", refit=2, cols="F15", seeds=(42,43,44), topk=None, leaves=None)), sort_keys=True, default=str))` — **совпал**. Этот хэш покрывает только объявление `LCfg`; значения HP не входят в него, а берутся кодом из состояния R2 (`t3s4/fit.py`: `STATE = state_dict({"hp": "common", "retr": 2})`, `params()` → `eng._params`). Тождество HP с R2 следует из чтения кода и метаданных (`UPR8.LG5.GF175_dev_s42.json`: `cfg`, `n_trees` 175, `features_all` — 15), а не из хэша. В `FIX_h5.json` у этой версии поля `hp` нет совсем.

| Параметр | Значение |
|---|---|
| boosting_type | `gbdt` |
| learning_rate | 0,02769771973560242 |
| num_leaves | 8 (в метаданных `leaves` = 1400 — сумма листьев 175 деревьев) |
| min_child_samples | 43 |
| colsample_bytree | 0,5278157918256439 |
| subsample / subsample_freq | 0,7582121057297435 / 1 |
| reg_alpha / reg_lambda | 0,09362030568149007 / 0,0037493167768524703 |
| max_depth / min_split_gain | 8 / 0,039341459075108734 |
| n_estimators | 175 ровно, без ранней остановки (было 250 у базы `T3S4.h5.K2`) |
| random_state | 42, 43, 44 |
| n_jobs | 2 (`t3s4.fit.NJOBS`; 1 у R2) |
| deterministic / force_row_wise | True / True |
| обучение | строки `fit` P-деления (без блока ES Y−2…Y−1), t⁺ ≤ 31.12.(A−1), `train = "fit"` |
| переобучение | раз в 2 года (модели 2017, 2019, 2021 dev; 2023, 2025 add) |
| признаки | 15 (`cols = F15`): без `rv_annualized, bv_annualized, jump_annualized, bv, volume, close, rskew, rkurt` |
| калибровка | КЛ1 |

## 4. Расхождения и что исправить владельцу выпуска (код и FIX мной не менялись)

1. `FIX_h5.json`, версия `T3S2.R2`, `hp.params` — это база `params_h5.json` (`boosting_type: dart`, `learning_rate` 0,1181, `num_leaves` 44, `n_jobs` −1…). **Эти значения не использовались при обучении**: `dart` перекрыт `gbdt`, а `learning_rate`, `num_leaves`, `min_child_samples`, `colsample_bytree`, `subsample`, `reg_alpha`, `reg_lambda` перекрыты HP по годам; `n_jobs` = 1. Примечание поля `hp.note` верно описывает порядок наложения, но таблица без пометки читается как итоговая. Предложение: в следующем выпуске записать эффективные параметры из раздела 2 (`hp_by_year`).
2. `params_sha` не включает ни `params_h5.json`, ни версию LightGBM, ни данные — подмена базового файла хэш не заметит (Д5). Закрыто только отдельной записью sha файла в манифесте.
3. Фактическое число деревьев по зёрнам 43 и 44 не сверялось.
