# GATES — А4 доказательства HAR-J, analitik, 06.12.2026

## G1 — --check harj_pod круг 11: вывод, код, время
CHECK: `time python3 -m models_v2.gl3v.harj_pod.pd_komanda --krug 11 --check; echo rc=$?`
EXPECT: вывод и rc записаны (ок или нет — факт)
EVIDENCE: «HARJ POD K11: … совпадают с пересборкой: ok», rc=0, real 18,15 с (15:54); повтор 16:25 — ok, rc=0, 16,12 с

## G2 — --check harj_itog2: вывод, код, время
CHECK: `time python3 -m models_v2.gl3v.harj_itog2.i2_komanda --check; echo rc=$?`
EXPECT: вывод и rc записаны
EVIDENCE: «check: ок», rc=0, real 31,29 с (15:54); повтор 16:25 — ок, rc=0, 27,03 с

## G3 — --check harj_gl3: вывод, код, время
CHECK: `time OMP_NUM_THREADS=2 python3 -m models_v2.gl3v.harj_gl3.g3_komanda --check; echo rc=$?`
EXPECT: вывод и rc записаны
EVIDENCE: «check: ок», rc=0, real 3,58 с (15:54); повтор 16:25 — ок, rc=0, 3,13 с

## G4 — pytest набора задания: passed/failed, время
CHECK: `python3 -m pytest -q tests/test_gl3v_harj_pod_*.py tests/test_gl3v_harj_itog2_*.py tests/test_gl3v_harj_gl3_*.py tests/test_gl3v_harj_k3_okno.py`
EXPECT: число passed/failed и время записаны
EVIDENCE: 139 passed, 0 failed, 49 warnings in 81.80s, rc=0 (15:54:46–15:56:08); повтор через подстановку BASE: 139 passed in 80.92s, rc=0

## G5 — карта мутаций mutations.md → тесты harj_pod (файл:строка)
CHECK: РУЧНОЙ — сопоставление текста правил и тестов; опора — grep по тестам и коду и прогон G6
EXPECT: таблица покрыто/нет в DOKAZ_OBZOR.md, у каждого — файл:строка
EVIDENCE: DOKAZ_OBZOR.md п. 2 (30 мутантов с файл:строка) и п. 3 (темы № 1, 7, 14, 15, 17, 23–26, 36–40, 43, 50, 52, 69, 100–106, 151, 158)

## G6 — мутанты в своей копии tmp/harj_dokaz_a/: ловит ли тест
CHECK: `python3 tmp/harj_dokaz_a/mut.py <теги>` (сводки mut_out/SVOD_E.txt, SVOD_SR.txt, SVOD_HV.txt)
EXPECT: по каждой подмене — пойман/не пойман, вывод записан
EVIDENCE: BASE rc=0 (139 passed); пойманы 16 из 30 (E01–E08, E10, E11, S04, S05*, R02, V01, M01, M02); не пойманы 14 (E09, E12, S01, S02, S03, R01, R03, R04, H01, H02, K01, C01, V02, V03)

## G7 — охрана дат > 03.02.2026 и data/fwd*: место в коде и тест
CHECK: `grep -rn "fwd\|test_locked\|OTL" models_v2/gl3v/harj_* models_v2/gl3v/common models_v2/gl3v/t1`; `python3 tmp/harj_dokaz_a/panel_max.py`
EXPECT: места найдены или отсутствие зафиксировано
EVIDENCE: в harj_pod/harj_k3/common запрета путей нет (одно упоминание — docstring g3_ohrana.py:2); отказ > 03.02.2026 только в harj_gl3 (g3_ohrana.py:20–39, тесты test_gl3v_harj_gl3_ohrana.py); common/data CUT full 2026-02-27; панель max 2026-02-03; движок видит даты ≤ 2025-12-30

## G8 — тест побитной неизменности рядов K11.Jl15 (sha256)
CHECK: `grep -rln "sha256\|hashlib" tests/test_gl3v_harj_*.py`; `shasum -a 256` рядов против README; grep sha POD/K11
EXPECT: найден тест или зафиксировано отсутствие; sha записаны
EVIDENCE: ITOG2/ryady 12/12 sha = README, git diff rc=0; тесты — самосверка с README (itog2_ryady.py:44–49, ryady_t2019.py:70–75); литерального sha нет; 15 файлов POD/K11/K11.Jl15.* не в git, sha нигде не записан (0 совпадений); снимки tmp/harj_dokaz_a/sha_*_now.txt

## G9 — счётчики просмотров и порядок карточка→коммит→счёт
CHECK: `python3 tmp/harj_dokaz_a/schet.py`; `python3 tmp/harj_dokaz_a/obhod.py`; `grep -n git models_v2/gl3v/harj_pod/*.py`
EXPECT: механизм описан с файл:строка, обход проверен
EVIDENCE: SCHET full 330 = 147+183, t2019 207 = 6+201, все круги K6–K11 сходятся; обход: --full/--test без --out — SCHET sha 396282950a558829 до и после, прямой E.forecast без реестра; git в harj_pod не вызывается

## G10 — список обязательных тестов с мутантами, оценка 0–10
CHECK: `grep -c "^| T" docs/plany/harj/CENTR/DOKAZ_OBZOR.md`
EXPECT: ≥ 6 строк тестов, у каждого мутант
EVIDENCE: 12; оценка 6/10 (DOKAZ_OBZOR.md п. 8); таблицы ≤ 60 знаков (`python3 tmp/harj_dokaz_a/shirina.py …` → 0)

## Реестр
закрыто 10 из 10 (G5 — ручной); ABANDON: 0; pending: 0
