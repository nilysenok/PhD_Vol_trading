# GATES_K40c — замечания проверки K40 (Д1–Д3) и лучшая пара (07.12.2026)

Задание: `docs/plany/kontr/zadaniya/K41_K40c.md`, лист K40c. Владение — как в задании. Не коммитить. Движок не трогать (его правит K41). Открытый период и `out/pravila/vorota/` не читать; сценарии ворот на настоящих данных не запускать.

G1 — Д1: корреляция пары — по `trading_ret` (как `KRUG_*.csv`, `VOROTA_*.csv`), рядом вторая строка по полному ряду со ставкой; тесты и мутант «полный ряд».
CHECK: `python3 -m pytest tests/test_kontr_pr_k40_c.py tests/test_kontr_pr_k40_para.py tests/test_kontr_pr_k40_vorota_para.py -q -p no:cacheprovider`
EXPECT: passed; мутант `test_mutant_korrelyaciya_polnyj_ryad` падает на подмене ряда
EVIDENCE: в составе G6: 739 passed; тесты `test_d1_*`, `test_mutant_korrelyaciya_polnyj_ryad` (подмена `RYAD = "total_ret"` → AssertionError, тест зелёный)

G1b — Д1 на данных разработки: пара AC01/AC01 из `para_smesh` даёт корреляцию столбца `korrelyaciya` из `KRUG_25.csv`.
CHECK: `para_smesh --s1 AC01 --s2 AC01 --vhod docs/plany/kontr/pravila --out <scratchpad>`, сверка csv
EXPECT: 0,246887 (след. бар) = `KRUG_25.csv`
EVIDENCE: разработка, по карточкам и обе на следующем баре: 0.246887; по полному ряду 0.398334 (в `VERIFY_K40.md` — 0,398)

G2 — Д2: `PAKET_AC01.md` — формулировка «по сдвигам, меняющим S1 (шесть)», сдвиги порога S2 отдельной строкой, слов «(д) выполнено» нет; раздел 6 — S1 и S2 отдельно на следующем баре; `PAKET_I06*` не изменились.
CHECK: `test_paket_ac01_sdvigi_po_s1`, `test_d2_*`, `test_paket_i06_ne_izmenilsya`; `git diff --stat -- 'docs/plany/kontr/pravila/PAKET_I06*'`; `grep -n "(д)" PAKET_AC01.md`
EXPECT: passed; diff пуст; «(д)» не найдено
EVIDENCE: passed (739); `git diff --stat` пуст; `grep "(д)"` пуст; 5б: «(б) сохраняют 2 из 6, (б) и (е) — 1 из 6», S2 — 0 из 8; раздел 6: S1 6 из 6 / 6 из 6, S2 8 из 8 / 7 из 8

G3 — Д3: тест `vorota_ustoj._schetchik` (граница дивидендов `VOROTA_KONEC`, ряды только `vorota`, счётчик чтений) и мутант «граница вперёд».
CHECK: `test_schetchik_granica_chteniya`, `test_mutant_granica_chteniya_vpered`
EXPECT: passed
EVIDENCE: passed (в 739); при границе +10 дней читаются 3 строки из 3 вместо 1 → AssertionError (мутант пойман)

G4 — Лучшая пара: `PARA_AD06_I06.*`, `PARA_AC01_I06.*`, `PARA_LUCHSHAYA.md` собраны, ширина ≤ 60, повтор побайтно; `ves` в `para_smesh` и `para_smesh_vorota` (тест на синтетике).
CHECK: `para_smesh --s1 AD06 --s2 I06`, `--s1 AC01 --s2 I06`, `--luchshaya`; повтор `--luchshaya` в scratchpad, `cmp`; pytest `test_ves_*`
EXPECT: код 0, `cmp` пуст, ширина ≤ 60
EVIDENCE: код 0; `cmp` пуст («same»); наибольшая ширина блока 48; `test_ves_*` passed

G5 — `PAKET_AC01*` пересобраны (с разделом точной устойчивости), повтор побайтно; `PAKET_I06*` не менялись.
CHECK: `paket --variant AC01 --out docs/plany/kontr/pravila --vhod docs/plany/kontr/pravila` и второй раз в scratchpad, `cmp`
EXPECT: код 0, `cmp` пуст
EVIDENCE: код 0, 15 файлов, `cmp` пуст; изменились `PAKET_AC01.md`, `_6_ustoj_2226.csv`, `_6b_sosedi.csv`, `_7b_popravka.csv` (просмотры в N)

G6 — `python3 -m pytest tests/test_kontr_pr_k3*.py tests/test_kontr_pr_k40_*.py -q -p no:cacheprovider`
EXPECT: зелёный
EVIDENCE: 739 passed, 1 warning (прежний RuntimeWarning `test_kontr_pr_k35_obem`), 105 с

G7 — только владение; файлы кода ≤ 500 строк.
CHECK: `git status --short`; `wc -l`
EXPECT: только файлы владения
EVIDENCE: мои файлы: `para_smesh.py` 239, `para_smesh_vorota.py` 97, `paket_ustoj.py` 385, `paket_ustoj2226.py` 110, `test_kontr_pr_k40_c.py` 193; остальные изменённые (`pokazateli_schet`, `razryv_otkr`, `variant*`, `ves`, `maks_pozicij`, `polosa_10m`, `*k41*`, `GATES_K41`) — лист K41
