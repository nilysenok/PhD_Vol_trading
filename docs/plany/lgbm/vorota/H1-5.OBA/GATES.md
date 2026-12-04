# GATES — лист В10-H1G (H1-5.OBA: режим full, ворота, листья цепочки h1), kodir, 05.12.2026

Лист готовит инструмент. `--gate --cand H1-5.OBA` на реальных данных не запускался; бары и признаки диапазона после 2021-12-30 не читались и не считались; единственное чтение данных после 2021 — `--leaves --cand H1-5.VOL` (панель и признаки объёма, без баров).

## G1 — тесты листа зелёные, мутанты пойманы
CHECK: python3 -m pytest tests/test_gl3v_lgbm_h1g_*.py tests/test_gl3v_lgbm_vorota_sha.py -q
EXPECT: все passed
EVIDENCE: 95 passed in 25.42s (bars 12, nan 7, misc 17, dev 17, gate 37 + охрана sha); код после отметки dev-equal не правился

## G2 — фильтр баров при чтении закрывает З4; мутант ловится
CHECK: python3 -m pytest tests/test_gl3v_lgbm_h1g_bars.py -q
EXPECT: passed; у честного ≤ одного пакета строк ≥ границы, у мутантов — больше
EVIDENCE: 12 passed in 1.47s (мутанты «фильтр после загрузки», «без досрочной остановки», «без фильтра в пакете»)

## G3 — загрузчик баров на реальных dev-файлах = таблице H1A побитно
CHECK: python3 -m models_v2.gl3v.lgbm_h1g --bars-equal --data-root /Users/nilysenok/Developer/PhD_Vol_trading_gl3v
EXPECT: 17 из 17 равны
EVIDENCE: «bars-equal: бумаг 17, строк таблицы H1A 32426, расходится: нет» (22 с)

## G4 — `--leaves --cand H1-5.VOL`: ряд = сохранённому побитно; LISTYA.csv 81 строка
CHECK: python3 -m models_v2.gl3v.lgbm_h1g --leaves --cand H1-5.VOL --data-root /Users/nilysenok/Developer/PhD_Vol_trading_gl3v
EXPECT: max |Δ ln F| = 0, побитно, 81 модель
EVIDENCE: «ok=True max|Δ ln F|=0.0 по частям chain/tr_raw/tr_es/tr_k1p/ens 0.0; ключи равны: True; побитно: True; моделей 81»; chain: деревьев 370.3, листьев 3070.3; tr_first: 370.3 / 3070.3; tr_final: 370.3 / 3186.6 (по 27 моделей); LISTYA.csv 82 строки с заголовком

## G5 — `--dev-equal --cand H1-5.OBA`
CHECK: python3 -m models_v2.gl3v.lgbm_h1g --dev-equal --cand H1-5.OBA --data-root /Users/nilysenok/Developer/PhD_Vol_trading_gl3v
EXPECT: ok=True; max|Δ ln F|=0.0; М17 dev 0.267819; отметка с sha
EVIDENCE: ok=True max|Δ ln F|=0.0 (chain, tr_raw, tr_es, tr_k1p, ens), М17 dev 0.267819, ключи равны, побитно; код 6d3ba27128ec1f523860fdbebfc0d8bf63823fa9f9eb953bc27c732920b6cb0f; отметка data/regen/gl3v_lgbm/h1g/H1-5.OBA.DEV_EQUAL.json

## G6 — `--sha` стабилен и равен sha в отметке
CHECK: python3 -m models_v2.gl3v.lgbm_h1g --sha (дважды) и чтение отметки
EXPECT: одинаковый sha, равный code_sha256 отметки
EVIDENCE: 6d3ba27128ec1f523860fdbebfc0d8bf63823fa9f9eb953bc27c732920b6cb0f ×3 (два вызова и отметка); модулей 111

## G7 — отказы `--gate` до чтения, после отказа файлов нет
CHECK: --gate --cand H1-5.OBA (нет строки в VOROTA.csv); --gate --cand H1-5.VOL; неизвестный флаг; ls
EXPECT: rc 1 / rc 1 / rc 2; нет замка, рядов full, VOROTA_REZULTAT.*
EVIDENCE: «ОТКАЗ: нет строки кандидата H1-5.OBA в …/docs/plany/lgbm/VOROTA.csv»; «ОТКАЗ: H1-5.VOL: набор без баров …»; «ОТКАЗ: one of the arguments … is required», rc 2; в data/regen/gl3v_lgbm/h1g только H1-5.OBA.DEV_EQUAL.json, в vorota/H1-5.OBA — DEV_EQUAL.md, DOPOLNENIE.md, GATES.md

## G8 — DOPOLNENIE.md: файл:строка у каждого звена, дни < 42 баров, выходные, остановка 2022
CHECK: python3 -m pytest tests/test_gl3v_lgbm_h1g_misc.py -q -k dopolnenie; тесты nan
EXPECT: passed
EVIDENCE: 1 passed (ссылки сверены с кодом); NaN-дни — 7 passed в test_gl3v_lgbm_h1g_nan.py (ручной ответ)

## G9 — охрана sha зелёная, чужое не тронуто
CHECK: pytest tests/test_gl3v_lgbm_vorota_sha.py; git status --short -- lgbm_h1f lgbm_h1a lgbm_h1b lgbm_itog docs/plany/lgbm/VOROTA.csv
EXPECT: passed; пусто
EVIDENCE: входит в 95 passed; git status по перечисленным путям пуст (в моих файлах только новые ?? lgbm_h1g, tests/…h1g*, vorota/H1-5.OBA, H1-5.VOL/LISTYA.csv)

## G10 — журнал чтений (ручной)
CHECK: РУЧНОЙ — журнал команд листа
EXPECT: чтений баров/признаков после 2021-12-30 нет; после 2021 только `--leaves --cand H1-5.VOL`
EVIDENCE: команды: --bars-equal (бары ≤ 2021-12-30), --dev-equal (dev), --leaves VOL (панель + объём, без баров), --sha, отказы --gate; значений OBA по t⁺ > 2021-12-31 не считалось

## Реестр
закрыто 10 из 10; ABANDON: 0; pending: 0
