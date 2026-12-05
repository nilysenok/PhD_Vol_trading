# GATES — лист В16-RVI22 (LightGBM h22, рычаг 6: RVI), kodir, 05.12.2026

Все команды — из корня копии; R = `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v`; `P` = `python3 -W ignore -m models_v2.gl3v.lgbm_h22v`. Время — по `date` (МСК).

## G1 — внешние файлы совпали с SHA256SUMS.txt
CHECK: `P --sums`
EXPECT: `sums: OK`
EVIDENCE: `sums: OK (sha внешних файлов = SHA256SUMS.txt)`; 163 из 163 строк SHA256SUMS.txt проверены `shasum -a 256` в 11:53 (0 расхождений) — rc 0

## G2 — проверка сдвига Д1 записана первой строкой журнала; ряды без прохода не используются
CHECK: `P --data-root R --sdvig` (сверка с `SDVIG.csv`) и первая строка `ZHURNAL.md`
EXPECT: все девять рядов и премия — пройдены; `сверка с SDVIG.csv: OK`
EVIDENCE: `sdvig: {'BRENT': True, 'IMOEX': True, 'OVX': True, 'RTSI': True, 'RVI': True, 'USD_BIRZH': True, 'USD_CB': True, 'VIX': True, 'VXEEM': True, 'RVI.prem': True} ; сверка с SDVIG.csv: OK` — rc 0; ZHURNAL.md п. 1 — запись 11:57

## G3 — карточки и PORYADOK зарегистрированы до первого обучения
CHECK: `P --check-cards`
EXPECT: `cards: OK` (sha = REGISTR.md; время регистрации раньше mtime любого ряда)
EVIDENCE: `cards: OK`; регистрация 2026-12-05 11:59:10; первый ряд обучения записан в 12:02 (`ls -ltr data/regen/gl3v_lgbm/h22v`)

## G4 — известный ответ 1: база ENS.K воспроизводится
CHECK: `P --data-root R --base`
EXPECT: М17 dev 0,434424 (допуск 5·10⁻⁷), max |Δ ln F| = 0
EVIDENCE: `base: М17 dev ENS.K 0.434424 (сохранённый ряд 0.434424; в задании 0.434424, допуск 5e-07); max |Δ ln F| 0.0e+00; строк 21097; max t⁺ 2021-12-30` / `base: DONE`

## G5 — известный ответ 2: код обучения листа без блока воспроизводит сохранённые F3 и MON побитно (шаг 2017, зерно 42)
CHECK: `P --data-root R --known`
EXPECT: `побитно: True` у обоих, `known: DONE`
EVIDENCE: `known: K_F3 год 2017 seed 42 против T3c3.NOES.h22.s42.parquet: строк 4284, max |Δ ln F| = 0.0, побитно: True`; `known: K_MON … T3c11.M22.h22.s42.parquet: … 0.0, побитно: True`; `known: DONE` (12:02)

## G6 — все обучения по карточкам выполнены (Fr, Mr, Fv по 15) и контрольные ряды по правилу карточки
CHECK: `P --data-root R --status` и `P --data-root R --need`
EXPECT: Fr, Mr, Fv — 15/15; `need: ничего`
EVIDENCE: Fr 15/15 (269 с, деревьев 798,5), Mr 15/15 (294 с, 804,0), Fv 15/15 (277 с, 792,3); `need: ничего (все нужные ряды обучены)`: ни одна строка не прошла (а)–(е), контроли по правилу карточки не обучались; справочно после просмотра обучены Mr_s, Mr_p, Mr_x (по 15)

## G7 — таблица воспроизводится: `--check` ничего не пишет и находит 0 расхождений
CHECK: `P --data-root R --check`
EXPECT: `check: OK`
EVIDENCE: `check: OK` (12:16)

## G8 — вердикт R2 по каждой ступени записан и ни одна принятая не пропущена
CHECK: `P --data-root R --table | grep принятые`
EXPECT: словарь принятия по H22-50…53
EVIDENCE: `принятые ступени: {'H22-50': False, 'H22-51': False, 'H22-52': False, 'H22-53': False}` — принятых 0 из 4; условия по строкам — `RVI22_DEV.csv` / `RVI22_VERDICT.csv`

## G9 — условие (з) «мир с исключением» и строка K1 — только у принятой
CHECK: РУЧНОЙ — условие не наступило (принятых нет): `P --data-root R --need` не требует рядов `*_x`, `accept` пуст
EXPECT: для принятых строк (з) и K1 нет; справка (з) у Mr помечена «справка-з»
EVIDENCE: принятых 0; строки «справка-з-H22-51» в `RVI22_DEV.csv` (Mr с исключением сама +4,24 %, членом +1,96 % к ENS.Kx — справка); K1 не считалась, дивидендные данные не читались (`RVI22_READ.csv`: ни одного файла дивидендов)

## G10 — тесты нового кода (синтетика + мутанты) и ворота не затронуты
CHECK: `python3 -m pytest -q -s tests/test_gl3v_lgbm_h22v.py tests/test_gl3v_lgbm_vorota_sha.py -W ignore`
EXPECT: passed, 0 failed; MUTANT-CAUGHT у мутантов (VIX без сдвига, RVI со значением d + 1, признак со знанием завтрашней RV, слой со строками t⁺ > d)
EVIDENCE: `32 passed` (16 тестов листа + тест sha ворот); `MUTANT-CAUGHT` ×4 (12:16)

## G11 — запрещённое не читалось, только dev
CHECK: `P --data-root R --check` (внутри: `RVI22_READ.csv` без запрещённых имён, max t⁺ ≤ 2021-12-30; внешние ряды — предикат даты ≤ 31.12.2021 и < 2026-03-02 при чтении, тест `test_read_ext_predicate_stops_at_cut`)
EXPECT: `check: OK`
EVIDENCE: `check: OK`; max t⁺ 2021-12-30; файлов `_add_`, full, VOROTA_REZULTAT, itog, srav, `--gate` не открывалось

## G12 — запись только в свои пути, git add не делался
CHECK: `git status --short -- models_v2/gl3v/lgbm_h22v tests/test_gl3v_lgbm_h22v.py docs/plany/lgbm/gipotezy_h22_r9 data/regen/gl3v_lgbm/h22v` и `git diff --cached --stat`
EXPECT: только `??` по своим путям; индекс не менялся мной
EVIDENCE: три записи `??` (пакет, тест, каталог docs), каталог данных не показывается git (игнорируется); `git add` не выполнялся

## Реестр
закрыто 12 из 12; ABANDON: 0; pending: 0 (G9 — ручной, условие не наступило)
