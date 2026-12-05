# REGISTR — карточки листа В15-H22H (LightGBM h22, рычаг 2: HAR-опора), 05.12.2026

Регистрация карточек — до написания кода обучения кандидата и до первого обучения кандидата. Время — по `date` (МСК), в момент вычисления sha256 командой `shasum -a 256`. Карточки после этой записи не меняются (проверка `--check-cards`: sha файла = sha здесь; время регистрации раньше mtime любого ряда в `data/regen/gl3v_lgbm/h22h/`). На момент регистрации каталог `data/regen/gl3v_lgbm/h22h/` пуст, кода пакета `lgbm_h22h` нет.

| id | файл | sha256 | время записи (date) |
|---|---|---|---|
| H22-45 | `docs/plany/lgbm/gipotezy_h22_r8/H22-45.md` | e9f650fa0469d81e5aa39ea8bf98e20d641f8d8c149e74c9e02f7402945115b0 | 2026-12-05 11:14:26 MSK |
| H22-46 | `docs/plany/lgbm/gipotezy_h22_r8/H22-46.md` | 7ec00b080dac7558ea0cfb38ffc8dba3cc3d4cff46a9b911646fb7b78dab12e0 | 2026-12-05 11:14:26 MSK |
| H22-47 | `docs/plany/lgbm/gipotezy_h22_r8/H22-47.md` | c92ed41aaae87bd9ed92a5a29c4142b069e0934caecd655edf5ff6c5190372f7 | 2026-12-05 11:14:26 MSK |
| H22-48 | `docs/plany/lgbm/gipotezy_h22_r8/H22-48.md` | 602e3e2125d9de2e3dba2cba32f0a465c766c47e2546e28b611f3ff4c22c5389 | 2026-12-05 11:14:26 MSK |
| PORYADOK | `docs/plany/lgbm/gipotezy_h22_r8/PORYADOK.md` | 76033a3571210de8ead58d22aaec82762bdffff7bc069dbb3b521fbe8dc6a653 | 2026-12-05 11:14:26 MSK |

Файл списка задетых пар (только чтение, чужая ветка): `PARY.csv` sha256 e8336ce71a63ca6b4d9afa254e90d628eb0030cf5c8edeb2b145bf7f43f95784; `PRAVILO.md` sha256 55a79539c977f5f722cee83863a821c6af9275d10caba47568e5362854d9af09.

До записи карточек проверено только на синтетике (не на данных проекта): `lightgbm.LGBMRegressor.fit(..., init_score=…)` в версии 4.6.0 — `predict` возвращает только сумму деревьев (init_score не прибавляется), поэтому прогноз = опора + `predict`; при init_score = среднему цели результат совпадает с умолчанием (boost_from_average) до 6·10⁻¹⁰. Состав (9 рядов, 4 ступени, 5 контролей), правила приёма и ожидания записаны до счёта; вариантов не было.
