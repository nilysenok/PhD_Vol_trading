# GATES — лист В4-H1F (режим full и команда ворот для H1-5.VOL), kodir, 04.12.2026

Команда `--gate` с чтением данных не запускалась (запускалась только в виде отказа без строки в `VOROTA.csv`). Реальные данные после 30.12.2021 не читались.

## G1 — `--dev-equal` rc 0, max |Δ ln F| = 0, отметка записана
CHECK: python3 -m models_v2.gl3v.lgbm_h1f --dev-equal --cand H1-5.VOL --data-root /Users/nilysenok/Developer/PhD_Vol_trading_gl3v
EXPECT: rc 0; max |Δ ln F| = 0 по рядам «+ объём», TR (сырой, ES, K1p), ансамблю; М17 dev ансамбля 0,272853; файл отметки с sha кода
EVIDENCE: rc 0; «dev-equal H1-5.VOL: ok=True max|Δ ln F|=0.0 по частям {'chain': 0.0, 'tr_raw': 0.0, 'tr_es': 0.0, 'tr_k1p': 0.0, 'ens': 0.0} М17 dev ансамбля 0.272853 (записано 0.272853); ключи равны: True; побитно: True; код 1635bf3754d93614a2a10ecd6095d2ecf10847549b0a509f87858696fcebfb39»; отметка `data/regen/gl3v_lgbm/h1f/H1-5.VOL.DEV_EQUAL.json`; 58 с. То же для H1-5.OBA (только dev): М17 dev 0.267819, max 0.0, 80 с.

## G2 — pytest своих тестов зелёный, мутанты пойманы
CHECK: python3 -m pytest tests/test_gl3v_lgbm_h1f*.py -q
EXPECT: все passed (отказы gate, замок до чтения, фильтр дат, dev-часть = dev, `--check` не пишет, граница ворот «≤», бары не читаются для VOL, мутанты)
EVIDENCE: «52 passed in 14.38s» (rc 0). Мутанты, пойманные тестами: проверка VOROTA/sha/свежести/отметки снята (8 параметров), замок после чтения, повтор разрешён (замок и результат), признак видит будущее, K1p шага Y берёт ES шага Y+1, фильтр даты снят, порог «<» вместо «≤», `check` пишет файл, подмена числа/ряда/md, чтение баров при наборе «объём», sha не меняется от правки члена замыкания.

## G3 — `--gate` без строки в VOROTA.csv: отказ до чтения данных; после отказа нет замка, ряда, результата
CHECK: python3 -m models_v2.gl3v.lgbm_h1f --gate --cand H1-5.VOL --data-root /Users/nilysenok/Developer/PhD_Vol_trading_gl3v; ls data/regen/gl3v_lgbm/h1f docs/plany/lgbm/vorota/H1-5.VOL
EXPECT: «ОТКАЗ: … нет строки …», rc ≠ 0; в списках нет GATE_LOCK, рядов full, VOROTA_REZULTAT.*
EVIDENCE: «ОТКАЗ: нет строки кандидата H1-5.VOL в …/docs/plany/lgbm/VOROTA.csv», rc 1; `ls`: h1f — только `H1-5.OBA.DEV_EQUAL.json`, `H1-5.VOL.DEV_EQUAL.json`; vorota/H1-5.VOL — `DOPOLNENIE.md`, `GATES.md`, (+ `OTCHET_V4_H1F.md`). Отказ для H1-5.OBA: «бары M10 в режиме full не готовятся…», файлов нет.

## G4 — sha замыкания кода напечатан `--sha`, повтор даёт то же
CHECK: python3 -m models_v2.gl3v.lgbm_h1f --sha (дважды)
EXPECT: одинаковый sha256 и список модулей
EVIDENCE: оба раза `1635bf3754d93614a2a10ecd6095d2ecf10847549b0a509f87858696fcebfb39`, модулей 100.

## G5 — DOPOLNENIE.md: у каждого звена файл:строка
CHECK: python3 -m pytest tests/test_gl3v_lgbm_h1f_misc.py -k dopolnenie -q (проверяет файл, строку и фрагмент каждой ссылки; у каждого пункта есть ссылка)
EXPECT: тест зелёный
EVIDENCE: «1 passed» (в составе 52 passed).

## G6 — в журнале команд нет чтения реальных данных после 30.12.2021
CHECK: РУЧНОЙ — перечень команд листа (в отчёте): `--dev-equal` (VOL, OBA; предикат `date < 2022-01-01` при чтении, бары `begin < 2021-12-31`), `--sha`, `--gate` (только отказы), `--check` (отказ «нет файлов»), pytest на синтетике
EXPECT: ни одна команда не читала строки ≥ 2022
EVIDENCE: перечень сверен; `--gate` с чтением данных не запускался. Оговорка: хук правки запускает чужие тесты репозитория (`*_real`, `*_tables`), я их не выбирал и не контролирую.

## Реестр
закрыто 6 из 6; ABANDON: 0; pending: 0
