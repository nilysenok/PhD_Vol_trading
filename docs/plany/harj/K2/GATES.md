# Гейты круга 2 (лестница HAR-J снизу, обучение без дефектных пар)

Карточка: `docs/plany/harj/LESTNICA_KRUG2.md` (1fdf8e75baf1ebab). Время — по `date` Мака, 04.12.2026. Закрыто 12 из 12.

## G1 — скан панели правилом, до обучения
CHECK: `grep '^день' docs/plany/harj/K2/SKAN.csv`
EXPECT: ровно одна строка: IRAO 2015-01-20, цена 0.0071 → 0.7615, ×107, RV дня 21.89
EVIDENCE: `день,IRAO,2015-01-20,0.0071,0.7615,107.253521,21.892281,,,,` — найден один день, других нет (правило |ln(close_t/close_{t−1})| > ln 5, панель до 31.12.2025, закрытий NaN нет).

## G2 — число исключённых пар по якорям и горизонтам
CHECK: `grep -c '^пары.*,23$' docs/plany/harj/K2/SKAN.csv; grep '^оценка' docs/plany/harj/K2/SKAN.csv`
EXPECT: 18 (якоря 2017…2025 × h1, h5), по 23 пары; среди строк оценки 2017–2025 дефектных пар 0
EVIDENCE: `18`; `оценка,,,,,,,1,eval,39492,0` и `оценка,,,,,,,5,eval,39492,0`.

## G3 — регистрация пар до счёта
CHECK: `grep -c '^reg,LS2\.' docs/otchety/gl3v/REESTR.csv; grep -c '^res,LS2\.' docs/otchety/gl3v/REESTR.csv; python3 -m models_v2.gl3v.harj_k2.run --check`
EXPECT: 14; 14; `ok` (регистрация раньше любого ряда, результат один на пару, карточка в регистрации = текущая)
EVIDENCE: `14`; `14`; регистрация 12:38:33, ряды dev 12:38:4x, full 12:38:50+; `--check`: «HARJ K2: регистрация, ряды, выбор и таблицы совпадают с пересборкой: ok». Реестр: записей 6342 → 6370, N программы 40211 → 40225.

## G4 — dev всех 14 ступеней, допуск
CHECK: `python3 -c "import json;d=json.load(open('data/regen/gl3v/HARJ/K2/DEV.json'));print(sum(v['admission']['admitted'] for v in d['steps'].values()),len(d['steps']))"`
EXPECT: 14 14
EVIDENCE: 14 14 (допущены все; прогнозы конечны и > 0, k ≤ 2, PIT-защита не сработала, контроль dev круга 1 пройден).

## G5 — выбор до full ступеней выше; ворота по full; первая снизу
CHECK: `cat docs/plany/harj/K2/H1/VYBOR.md docs/plany/harj/K2/H5/VYBOR.md` и mtime рядов full выше выбранной позже VYBOR (`--check`)
EXPECT: выбор записан раньше full ступеней выше; выбрана первая снизу ступень с М17 full ≤ цели
EVIDENCE: h1 VYBOR 12:38:50 — H1-1a, М17 full 0.428959 ≤ 0.48; h5 VYBOR 12:38:51 — H5-1a, 0.679377 ≤ 0.74. Full остальных: h1 1b 12:38:57, h5 1b 12:38:59 — позже. `--check` ok.

## G6 — контроль воспроизведения круга 1 (14 ступеней, dev и full)
CHECK: `python3 -m pytest tests/test_gl3v_harj_k2_real.py -q -k "control or selection"`
EXPECT: исключение выключено → ряды круга 1 до 1e-9; включено → ключи, rv, t⁺ те же
EVIDENCE: passed; в `CONTROL.json` и `DEV.json` max_rel_f = 0.0 у всех 28 сверок (14 × dev, full), keys_equal True; ключи с исключением = круг 1 у всех 28.

## G7 — числа выходов равны независимому пересчёту из рядов
CHECK: `python3 -m pytest tests/test_gl3v_harj_k2_real.py -q`
EXPECT: STUPENI (М17 dev/full круга 1 и 2), GODA (два усреднения), скан, реестр — совпадают с пересчётом (свой QLIKE, без функций пакета)
EVIDENCE: 6 passed.

## G8 — известный ответ на синтетике
CHECK: `python3 -m pytest tests/test_gl3v_harj_k2_known.py -q`
EXPECT: дефект сдвигает коэффициенты (|Δ| > 0,2, γ_J > 10), исключение по правилу возвращает их; побитно = чистая панель с теми же исключёнными парами; σ̂² без дефектных пар; строки оценки те же; excl = False = движки круга 1
EVIDENCE: 8 passed.

## G9 — мутанты падают
CHECK: `python3 -m pytest tests/test_gl3v_harj_k2_mut.py -q`
EXPECT: окно не проверено; цель не проверена; список дат вместо порога; порог 500; исключение в строках оценки; σ̂² с дефектными; закрыто + 1; ворота по dev; выбор по минимуму full; full выше до записи; без остановки; расчёт до регистрации — тест падает на мутанте и проходит на боевом коде
EVIDENCE: 14 passed (каждый мутант ловится через `pytest.raises` / сравнение с боевым результатом).

## G10 — порядок работ и «--check не пишет»
CHECK: `python3 -m pytest tests/test_gl3v_harj_k2_run.py -q`
EXPECT: регистрация после скана и один раз; смена кода/карточки блокирует расчёт; `--check` и неизвестный флаг ничего не пишут; запись выбора раньше full ступеней выше; VYBOR не перезаписывается
EVIDENCE: 6 passed. Вместе G8–G10 и G7: `34 passed in 10.32s` (четыре файла `tests/test_gl3v_harj_k2_*.py`).

## G11 — регрессия кругов 1 (чужие пакеты не тронуты)
CHECK: `python3 -m pytest tests/test_gl3v_harj_h1_known.py tests/test_gl3v_harj_h1_pit.py tests/test_gl3v_harj_h1_real.py tests/test_gl3v_harj_h1_walk.py tests/test_gl3v_harj_h5_card.py tests/test_gl3v_harj_h5_engine.py tests/test_gl3v_harj_h5_run.py -q`
EXPECT: все проходят (код `harj_h1`, `harj_h5` не менялся)
EVIDENCE: `129 passed in 60.29s`.

## G12 — файлы и компиляция
CHECK: `python3 -m py_compile models_v2/gl3v/harj_k2/*.py && wc -l models_v2/gl3v/harj_k2/*.py`
EXPECT: компилируется; каждый файл ≤ 500 строк
EVIDENCE: compiled; наибольший файл — `out.py` 219 строк.
