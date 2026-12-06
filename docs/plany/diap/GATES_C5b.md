# GATES Ц5б — поле `vtoroe`, пробелы тестов ядра (kodir, 06.12.2026, старт 17:46, конец 18:05)

Рабочий каталог: `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_diap`. Режим только `razrabotka` (`zagruzit("proverka")` не вызывался).

| Гейт | CHECK | EXPECT | EVIDENCE |
|---|---|---|---|
| G1 тесты | `python3 -m pytest tests/diap -q -k "test_c_variant or test_c_signaly or test_c_ispolnenie or test_c_otbor or test_c_dvizhok or test_c_c4 or test_c_vtoroe"` | 0 failed | `378 passed, 1241 deselected in 36.99s`; шире `-k test_c_`: `543 passed` (с файлами соседа) |
| G2 мутации | `python3 scratchpad/mut5b.py` (копии в `scratchpad/m5b/`, `C_DIAP_SKRIPTY`) | все 18 подложенных пойманы, `base` зелёный | V1…V12, K1, K2a–d, K3 — «ПОЙМАНА»; `base: 378 passed` (таблица — в `C5b_OTCHET.md`); V5 и V6 не были пойманы с первого раза — добавлены тесты, повтор: пойманы |
| G3 сверка | `scratchpad/sverka_u1.py` (M10, `razrabotka`) | U1 ≈ 2,311138 / 7,055870 / −12,962896 / 52,952173 | слой данных до исключения выходных (HEAD `c_dannye.py`): 2,311138 / 7,055870 / −12,962896 / 52,952173 — совпало до 6 знаков; текущий слой (соседа, без выходных): 2,335091 / 7,123141 / −12,887865 / 52,989881, причина названа (разность шире третьего знака целиком от исключения выходных дней, база A1 сдвигается так же) |
| G4 размеры | `wc -l`; проверка длины функций по `ast` | файл ≤ 500, функция ≤ 60 | `c_variant` 232, `c_signaly` 163, `c_ispolnenie` 367, `c_otbor` 104, `c_dvizhok` 261, `test_c_vtoroe` 279, `test_c_ispolnenie` 500, `test_c_signaly` 224; функций > 40 строк нет |
| G5 время | время `poschitat` U1 на M10 | ≤ 5 с | 0,69 с (прогрев кэша numba), 1,88 с на «холодном» старте; A1 0,19 с |
| G6 замечания ревизора | раздел «Замечания ревизора» отчёта | каждое названо | да, `C5b_OTCHET.md` |

Закрыто 6 из 6.
