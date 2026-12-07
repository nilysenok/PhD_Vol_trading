# GATES_V34 — независимая проверка листа K40 (07.12.2026 по `date`)

Задание: `docs/plany/kontr/zadaniya/V33_V34.md`, раздел V34. Скрипты: `/private/tmp/claude-501/-Users-nilysenok-Developer-PhD-Vol-trading/7977fdfb-8586-44f7-a284-df7086de00a3/scratchpad/v34/`. Код и тесты не менялись, не коммичено.

G1 — устойчивость AC01 на разработке (без бумаги, 8 сдвигов, бутстрап) воспроизведена своим кодом.
CHECK: `PYTHONPATH=. python3 …/v34/run34.py` затем `PYTHONPATH=. python3 …/v34/analiz34.py`
EXPECT: расхождение ≤ 1·10⁻⁶; сдвиги: 4 из 8 по (б), 3 из 8 по (б)+(е); бутстрап в допуске 0,1
EVIDENCE: без бумаги 68 строк ≤ 5,0·10⁻¹⁰; сдвиги 24 строки ≤ 4,6·10⁻¹⁰, флаги 24 из 24; 4 и 3; бутстрап [0,189; 1,386] (авт. [0,189; 1,386]), мои зёрна ≤ 0,01

G2 — пара AC01 + I06: мера и планка на разработке и ячейки открытого периода.
CHECK: `PYTHONPATH=. python3 …/v34/para34.py`, `python3 …/v34/para34b.py`
EXPECT: разработка мера 129,1 %, планка 1, корреляция 0,115; открытый период 81,2 % и 0
EVIDENCE: мера 129,1210, планка 1; корреляция по `total_ret` 0,1145 (по `trading_ret` −0,0510 — замечание Д1); открытый 81,2087 / 80,7714 / 81,2184 / 80,7813, планка 0 везде; контроль AC01/AC01 65,3362, I06/I06 81,2920

G3 — код чтения открытого периода: тесты автора на синтетике и два своих мутанта (копия в scratchpad).
CHECK: `PYTHONDONTWRITEBYTECODE=1 python3 -m pytest tests/test_kontr_pr_k40_*.py tests/test_kontr_pr_k33*.py -q -p no:cacheprovider`; то же в `…/v34/mut` с мутантами
EXPECT: репозиторий — зелёный; мутанты падают
EVIDENCE: 53 passed (репозиторий и чистая копия); M2 (maks_sig только в S1) — 2 failed; M3 (запись после чтения) — 2 failed; M1 (граница +60 дней) — 53 passed, пробел теста (VERIFY_K40, Д3)

G4 — строки `PROSMOTRY.csv`: 26 (AC01) и 2 (пара), повтор 0, восемь сдвигов.
CHECK: `nuzhnye(spisok_sdvigov("USTOJCHIVOST_AC01_sdvig.csv"))` (чтение, без записи); тесты `test_zapusk_ac01_chislo_chtenij`, `test_para_iz_odnogo_varianta_odna_stroka`
EXPECT: 26; 2
EVIDENCE: 26 (17 + 8 + 1), список из 8 имён; тесты passed

G5 — запреты: данные ≥ 2022 и `vorota/` не читались, сценарии ворот не запускались, репозиторий не изменён.
CHECK: `git status --short`
EXPECT: только неотслеживаемые `moex_volatility/kontr/out/` и мои `VERIFY_K40.md`, `GATES_V34.md`
EVIDENCE: выполнено (до записи отчёта — только `?? moex_volatility/kontr/out/`)

G6 — отчёт `VERIFY_K40.md`: первой строкой вердикт.
CHECK: `head -1 docs/plany/kontr/pravila/VERIFY_K40.md`
EXPECT: строка начинается с «ВЕРДИКТ: подтверждено» или «не подтверждено»
EVIDENCE: «ВЕРДИКТ: подтверждено — …»

Закрыто 6 из 6; замечания Д1–Д3 вынесены в `VERIFY_K40.md`.
