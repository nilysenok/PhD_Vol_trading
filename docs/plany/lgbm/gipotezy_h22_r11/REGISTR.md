# REGISTR — карточки H22-61, H22-62, H22-63 листа В18-STAC (LightGBM h22, стационарные внешние признаки), 05.12.2026

Регистрация — до первого обучения кандидата. Время — по `date` (МСК) в момент `shasum -a 256`. Файлы ниже после этой записи не меняются (`--check-cards`: sha файла = sha здесь; время регистрации раньше mtime любого ряда `H22-6*.json` в `data/regen/gl3v_lgbm/h22s/`). На момент регистрации каталог `data/regen/gl3v_lgbm/h22s/` пуст, обучений нет; прочий код листа (хранение, обучение, счёт, тесты) пишется после регистрации; `GATES.md` записан раньше. Классификация внешних столбцов (`KLASSIFIKACIYA.csv`), правило преобразования (`define.py`) и сборка матриц (`matrix.py`) зарегистрированы до обучения.

REGISTERED_AT: 2026-12-05 13:35:53 MSK

| id | файл | sha256 | время записи (date) |
|---|---|---|---|
| H22-61 | `docs/plany/lgbm/gipotezy_h22_r11/H22-61.md` | dc47f10a64a2f43b8dab3ae682021006bbe8a7ac2651662ba42707110990c6d9 | 2026-12-05 13:35:53 MSK |
| H22-62 | `docs/plany/lgbm/gipotezy_h22_r11/H22-62.md` | 008316f57feea83cf0ce17a5f3a5eff7c427ab397d48c2cd91bc26ed940a9d42 | 2026-12-05 13:35:53 MSK |
| H22-63 | `docs/plany/lgbm/gipotezy_h22_r11/H22-63.md` | b22055a7513debe83a4be35b58301b2308c2d536d896e4ebe252215d85015ffd | 2026-12-05 13:35:53 MSK |
| PORYADOK | `docs/plany/lgbm/gipotezy_h22_r11/PORYADOK.md` | fc7bbac2861ec458a61a5bd5c05612fe3bb2a002718cbed51d52425610a167da | 2026-12-05 13:35:53 MSK |
| KLASSIFIKACIYA | `docs/plany/lgbm/gipotezy_h22_r11/KLASSIFIKACIYA.csv` | a53054bc15f89b71741156cf7d9fb717b39a7a4e498f2706046f03481bfa423e | 2026-12-05 13:35:53 MSK |
| define | `models_v2/gl3v/lgbm_h22s/define.py` | d2d0baf8e6bce571af942b46c711519837466f474999d43c3924cb60fee3d3d4 | 2026-12-05 13:35:53 MSK |
| matrix | `models_v2/gl3v/lgbm_h22s/matrix.py` | 1938cfd9ae3668b2fa6f5de24e8f23178dc31d2100fe31a920b5d8a28454cb60 | 2026-12-05 13:35:53 MSK |

Состав (3 ступени, b = 0 и 1…8, зёрна 42 / 43 / 44, 810 обучений), правило приёма (а)–(ж) Л-023 и ожидание числом записаны до счёта; вариантов не просматривалось.
