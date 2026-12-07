# GATES — K32a: основной ряд ставки (ключевая по датам вступления), прежний рядом; 07.12.2026

Рабочая копия `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_kontr`, ветка `gl3-v-kontr`, без коммита.

## G1 — новые тесты зелёные
CHECK: `python3 -m pytest tests/test_kontr_pr_k32a_*.py -q -p no:cacheprovider`
EXPECT: все passed, 0 failed
EVIDENCE: 21 passed in 2.13s (07.12.2026)

## G2 — мутанты падают (шесть)
CHECK: тесты `test_mutant_*` в `tests/test_kontr_pr_k32a_stavka.py` и `_vorota.py` (каждый запускает проверку под подложенной ошибкой и требует падения проверки)
EXPECT: passed; мутанты: дата решения вместо вступления; выходные как 1 день; основной = прежнему; значения после 03.02.2026 читаются; столбцы «прежняя» из основного ряда; сверка с прежним числом отключена
EVIDENCE: все шесть `test_mutant_*` passed в прогоне G1 (проверка под мутантом упала, как требуется)

## G3 — прежние тесты
CHECK: `python3 -m pytest tests/test_kontr_pr_*.py -q -p no:cacheprovider`
EXPECT: без падений либо перечень упавших прежних (имя и причина) в отчёте
EVIDENCE: 5 failed, 2379 passed (147 с). Упали: test_kontr_pr_dannye_stavka.py::test_na_2022_plus_pobitno_ravna_prezhnej и ::test_ravenstvo_ne_zavisit_ot_dat_do_2022 (умолчание stavka() стало основным рядом — замысел K32a); test_kontr_pr_k21_hesh.py (2 теста) и test_kontr_pr_k25_oshibki.py::test_hesh_kartochek_bez_rang_raven_prezhnemu — хэши карточек, причина в variant.py (правка K35, не мой файл)

## G4 — регресс разработки
CHECK: `sh .../scratchpad/regress.sh 20 21 <временный каталог>` (из корня копии)
EXPECT: «plohih priznak: 0»
EVIDENCE: «sravneno fajlov: 20; plohih priznak: 0»

## G5 — VOROTA_STAVKA.csv, 44 варианта, сверка с прежними числами
CHECK: `python3 -m moex_volatility.kontr.pravila.vorota_stavka --out docs/plany/kontr/pravila`
EXPECT: код 0; «сверка с прежними: 44 из 44»; в файле 44 уникальных `variant`
EVIDENCE: «сверка с прежними: 44 из 44 вариантов (1214 строк)»; rc=0; variant.nunique() = 44; PROSMOTRY.csv — 44 строки (vid = pereschet_stavki)

## G6 — равенство на разработке
CHECK: тест `test_razrabotka_pobitovo` в `tests/test_kontr_pr_k32a_stavka.py`
EXPECT: passed (np.array_equal на 2015-03-27 … 2021-12-30)
EVIDENCE: passed (в составе G1)

## G7 — git status только владение
CHECK: `git status --short`
EXPECT: только файлы владения K32a (файлы K35 и `moex_volatility/kontr/out/` — не мои)
EVIDENCE: мои: DANNYE.md, DVIZHOK.md, stavka_razrabotka.py, vorota.py, stavka_klyuchevaya.py, vorota_stavka.py, 2 теста, GATES_K32a.md, VOROTA_STAVKA.csv, PROSMOTRY.csv (создан командой, требуется заданием); остальное — K35 и прежний untracked `out/`

## G8 — файлы кода ≤ 500 строк
CHECK: `wc -l` по моим файлам
EXPECT: каждый ≤ 500
EVIDENCE: 61, 184, 180, 77, 134, 179

## Реестр
закрыто 8 из 8; ABANDON: 0; pending: 0 (в G3 — перечень упавших прежних)
