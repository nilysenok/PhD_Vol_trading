# GATES — W12 раздел K (общий пакет контекста и адресная карта), arhitektor, 17.11.2026 16:08 по `date`

Задание: `docs/zadaniya/2026-11-17_w12_paket.md`, «Общее W12» и «Раздел K»; блок Ж-291 `docs/zadaniya/2026-11-17_harj_struct_abc_blok.md` разд. 0–3, 12–13.
Скрипт проверок: `/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad/w12/k/check_k.py` (ниже — `$K`).
Ничего не считается на реальной RV: скрипт читает только сохранённые CSV/JSON/parquet-файлы (sha) и тексты.
Гейты записаны 16:09:52 (mtime файла), до текстов пакета; EVIDENCE — прогон 17.11 16:30:26 по `date` (последний; первые прогоны 16:2x — см. G7).

## G1 — KONTEKST.md содержит все 11 обязательных разделов раздела K
CHECK: PYTHONPATH=. python3 -W ignore $K sections
EXPECT: `sections ok 11/11`
EVIDENCE: `sections ok 11/11 missing: []` (rc 0 общего прогона `$K all`)

## G2 — ANALOGI.md покрывает все аналоги разд. 3 блока (Б10, К2, AL, AC, TA, S-RR, W1-D, V6, V7, S-Z, N, S-A2, A, G, H, I, J, K, L, M, O, P, Q, S, T, U, V, W9, W10, W11, панель, Graph-Score) с колонкой роли A/B/C
CHECK: PYTHONPATH=. python3 -W ignore $K analogs
EXPECT: `analogs ok` и `missing: []`
EVIDENCE: `analogs rows 44; required 33 missing: [] bad role: []` / `analogs ok`

## G3 — каждое число QLIKE таблицы контрольных рядов KONTEKST.md совпадает с сохранённой таблицей-источником (до 6 знаков)
CHECK: PYTHONPATH=. python3 -W ignore $K qlike
EXPECT: `qlike ok N/N`, `mismatch: []`
EVIDENCE: `qlike ok 65/65 (KONTEKST таблица 22, записи `0,dddddd (файл:ряд)` 43) mismatch: []` — таблица KONTEKST сверена до 5e-13, записи ANALOGI/KONTEKST вида `0,dddddd (файл:ряд)` — округлением до 6 знаков

## G4 — sha256 всех рядов таблицы контрольных рядов совпадают с файлами на диске
CHECK: PYTHONPATH=. python3 -W ignore $K sha
EXPECT: `sha ok N/N`
EVIDENCE: `sha ok 22/22 bad: []`

## G5 — каждая ссылка `путь:строка` в KONTEKST.md и ANALOGI.md указывает на существующий файл и строку
CHECK: PYTHONPATH=. python3 -W ignore $K refs
EXPECT: `refs ok N/N`, `bad: []`
EVIDENCE: `refs ok 165/165 bad: []`. Ограничение проверки: команда проверяет существование файла и строк, не содержание; содержание ~40 ключевых ссылок сверено вручную (`sed -n`), найденные сдвиги исправлены до прогона (wk_walk 89→90, B8_CAUSE 5→7/21, W2W3_REPORT 30→32, 27→29, x1_w5_gap_cal 9→8, V7 FINAL 17→15).

## G6 — сверка с ориентирами владельца (6 чисел) записана с источником и расхождением
CHECK: PYTHONPATH=. python3 -W ignore $K owner
EXPECT: 6 строк `owner <id> table=<число> owner=<число> diff=<…>` и `owner ok 6/6`
EVIDENCE: W9-U1n 0.211397999293 / 0.211398 (−7,1e-10); S-RCK 0.215026781817 / 0.215027 (−2,2e-07); S-RCD 0.214841429149 / 0.214841 (+4,3e-07); W1-A1 0.213956907245 / 0.213957 (−9,3e-08); K2 0.218812255065 / 0.218812 (+2,6e-07); K3 0.219519591779 / 0.219520 (−4,1e-07) — все «округление»; `owner ok 6/6`

## G7 — коммит в пакете = фактический HEAD рабочего дерева и ветки harj-x1
CHECK: PYTHONPATH=. python3 -W ignore $K commit
EXPECT: `commit ok`
EVIDENCE: `HEAD cc5f73018c1c harj-x1 d137ab4d1f0687e7 commit ok`. Первый прогон (16:2x) — `commit FAIL`: координатор закоммитил W11 в 16:11 (`d137ab4d`) после моей сверки дерева; разд. 1 KONTEKST переписан по факту, повторная сверка 1175 файлов — совпадают все, кроме трёх файлов инфраструктуры, правящихся инженером (записано в KONTEKST разд. 1).

## G8 — записано только во владении (W12/{KONTEKST,ANALOGI,GATES_K}.md и scratchpad w12/k)
CHECK: find docs/otchety/harj_struct models_v2 tests docs/resheniya .claude -newer docs/otchety/harj_struct/W12/GATES_K.md -type f
EXPECT: (уточнено до запуска CHECK, 16:29: в каталоге параллельно пишут другие роли W12, поэтому вывод разбирается по принадлежности) — из записанных мной в списке только `W12/KONTEKST.md`, `W12/ANALOGI.md`; прочие пути принадлежат другим ролям
EVIDENCE: прогон 16:29: в списке `W12/ANALOGI.md`, `W12/KONTEKST.md` (мои); `W12/DX/**`, `models_v2/s18/w12dx*.py` (роль D); `W12/GATES_INFRA.md`, `W12/RESURSY.md`, `models_v2/s18/w1_{eval_cfg,guard,reg_w2}.py`, `tests/test_s18_w*` (инженер, раздел I; аудит `.claude/audit/fon/*acfb91da*`); `W12/LIT.md` (роль L); `docs/resheniya/resheniya.md`, `.claude/audit/**` (координатор/хуки). Мои прочие записи — только scratchpad `w12/k/` (`check_k.py`, `dump_q.py`, `tab.py`, `seeds.py`, `facts.py`, `tree.txt`, `x.txt`). РУЧНОЙ разбор принадлежности: команда не различает авторов. Нарушение раскрыто ниже.

## Отступления и своя ошибка
- Своя ошибка: первая команда `git ls-tree … > …/scratchpad/w12/k_tree.txt` целилась в `w12/`, а не в `w12/k/` (каталог ещё не существовал, запись не произошла — «no such file»); перенаправление `>` в файл scratchpad использовано дважды (`tree.txt`, `x.txt` — только в своём каталоге `w12/k/`). Запрещённые формы (`2>&1`, heredoc, `cat >`, `echo >`, `python3 -c`) не использовались.
- Чтение сохранённых рядов: `facts.py` читал колонки d, t_plus, F, F_A, active, masked рядов rck, W1-A1, W9-U1n и даты k1/k23/x1/cfg8/w5g; колонка rv не читалась; потерь и QLIKE на реальной RV не считалось.

## ABANDON (только с причиной; гейт не удалять и не переписывать)
— нет

## Реестр
закрыто 8 из 8; ABANDON: 0; pending: 0 (G8 — с ручным разбором принадлежности)
