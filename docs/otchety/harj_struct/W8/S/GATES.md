# GATES — W8/S, стадия А: закрепление уровня внутренней поправки (Ж-284), исследователь-разработчик S, 16.11.2026

Гейты записаны до первого запуска кода команды: файл 23:20:55 MSK, первый запуск 23:21:06 по `date`. EVIDENCE заполнено в 23:31.

Статус: DEVELOPMENT. На реальной RV t⁺ ничего не считается: в `ws_chk._D` поле rv := NaN. Вывод команд — scratchpad `/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad/w8/s/` (<sp>).

Пороги допуска объявлены здесь до первого запуска на синтетике: A-B8 0,50 %, A-NZ 0,40, A-SH 0,50 / 0,25. Выбор ограничения — (б) mean_T A = 1, EXPECT G2.

## G1 — seeds разработки объявлены до первого запуска
CHECK: `stat -f "%Sm %N" -t "%H:%M:%S" docs/otchety/harj_struct/W8/S/SEEDS.md <sp>/pre.out <sp>/dbg_fitc.out`
EXPECT: время SEEDS.md раньше времени первого вывода; все seeds кода (`ws_syn.PRE_*`, `ws_chk.CFG`) — из SEEDS.md
EVIDENCE:
- SEEDS.md — 23:16:13. Первый запуск `--pre` — 23:21:06 (`date` в консоли; упал на сходимости S1c, вывод перезаписан). `dbg_fitc.out` — 23:21:29, `pre.out` — 23:22:35.
- Seeds кода: `PRE_*` = 61700…61703, smoke = 61710…61759 / 61800…61819 / 61850…61859, admit = 53000…53049 / 53100…53119 / 53200…53209 — все из SEEDS.md.
- Отладочный скрипт `dbg_fitc.py` брал только `PRE_NULL`, `PRE_RED`, `PRE_BIAS`. Закрыт.

## G2 — одно ограничение, отличия трёх ограничений, выбор с обоснованием до расчёта (DIFF.md разд. 1)
CHECK: `grep -n "^## 1\|Йенсен\|Взвешивание уровнем F⁰\|Масштабная инвариантность\|Выбор — (б)" docs/otchety/harj_struct/W8/S/DIFF.md`
EXPECT: разд. 1 с формулами (а), (б), (в), неравенством Йенсена, весом F⁰, масштабной инвариантностью QLIKE; выбрано (б) mean_T A = 1
EVIDENCE:
- Строки 7, 15, 17, 19, 23 найдены: таблица (а)/(б)/(в) с m_a, m_b, m_c; Йенсен; вес F⁰; инвариантность; калибровка QLIKE; выбор (б).
- Текст DIFF.md написан в 23:26, после прогонов разработки; выбор записан здесь раньше, в 23:20:55. Раскрыто в DIFF.md и CARD.md.
- Закрыт.

## G3 — свойство на конечном прогнозе после обрезки: каждый активный месяц, все 4 ряда, 3 мира; проверка не слепа к ограничению (а)
CHECK: `python3 -W ignore -m models_v2.s18.ws_chk --pre > <sp>/pre2.out`; `grep "^level" pre2.out`
EXPECT: max |mean_T A − 1| ≤ 1e-12, обрезанных строк T 0 у всех; мутант (а) > 1e-6; `level: ok`
EVIDENCE:
- rc 0 (23:29). 12 строк (4 ряда × нуль 61700 / перераспределение 61701 / смещение 61703), по 75 активных месяцев.
- max |mean_T A − 1| от 2,2e-16 до 4,4e-16, обрезанных строк T 0.
- Мутант (а): 1,05e-02.
- `level: ok`. Закрыт.

## G4 — вложения: пустой пул → S-RCK побитно; θ̂ S1n/S2n/S1ne = W6-Q1/Q2/Q1e побитно (и T, XT, XR); ln A отличается только постоянной месяца
CHECK: `grep "^nest" <sp>/pre2.out`
EXPECT: True; разброс ≤ 1e-12; нетавтологичность: S1n ≠ W6-Q1 на мире смещения, S1c ≠ S1n; `nest: ok`
EVIDENCE:
- Пустой пул (rv = NaN) → F = S-RCK побитно у 4 рядов: True.
- θ̂, T, XT, XR побитно True у трёх пар в двух мирах; разброс внутри месяца ≤ 1,1e-16.
- Нетавтологичность: 0,0895 и 2,02e-02.
- `nest: ok`. Закрыт.

## G5 — Q2: «переобучение под ограничением» тождественно нормировке (формула DIFF.md разд. 3 + код)
CHECK: `grep "^q2dup" <sp>/pre2.out`
EXPECT: max |Δ наклонов| и |Δ ln A| при сдвиге цели ≤ 1e-10; `q2dup: ok`
EVIDENCE:
- 74 месяца; 2022-04-29 целиком в маске, пропущен.
- max |Δ наклонов| 5,5e-16, max |Δ ln A| 4,2e-15.
- `q2dup: ok`; лемма — DIFF.md разд. 3. Закрыт.

## G6 — S1c: градиент и гессиан = конечные разности, KKT, не хуже точки S1n, старты фиксированы
CHECK: `grep "^fitc" <sp>/pre2.out`
EXPECT: |Δ∇|, |ΔH| ≤ 1e-6; max |∇| ≤ 1e-8; цель S1c − цель(наклоны W6-Q1) ≤ 1e-12; `fitc: ok`
EVIDENCE:
- |Δ∇| 1,2e-10, |ΔH| 1,2e-09; max |∇| 8,7e-13 (порог ужесточён в коде до 1e-10).
- Цель S1c − цель в наклонах W6-Q1: max −6,6e-07.
- Старт 1 выбран в 75 месяцах из 75, |Δβ| между стартами 3,2e-13.
- `fitc: ok`. Закрыт.

## G7 — PIT: порча будущего не меняет прогнозы ≤ d*; порча пары пула видна; «закрыто + 1» отказан
CHECK: `grep "^pit" <sp>/pre2.out`
EXPECT: три d* True; S1n/S1c/S2n видят порчу; три отказа; `pit: ok`
EVIDENCE:
- d* = 2021-06-08, 2024-01-08, 2026-07-14: True.
- Порча пары t⁺ = 2021-06-01, 2024-01-03, 2026-07-01 видна у ws1n, ws1c, ws2n.
- Мутант «закрыто + 1» отказан у трёх.
- `pit: ok`. Закрыт.

## G8 — сдвиг 252 сессии у S1ne, маска K1e; входы и 75 активных месяцев
CHECK: `grep "^shift\|^inputs\|^act" <sp>/pre2.out`
EXPECT: `shift: ok`, `inputs: ok`, `act: ok`
EVIDENCE:
- Лаг 252/252, без переноса; маска K1e — 22 строки.
- rck 97d6fff21834…, склад wk-1 d377b46b168f…; 75 месяцев с 2020-08-03.
- Все три ok. Закрыт.

## G9 — скан изоляции команды S
CHECK: `grep "^scan" <sp>/pre2.out`
EXPECT: `scan: ok` (требует строки `"W8": "STUV"` в `w1_reg_w2.WAVE_TEAMS` — инженер I)
EVIDENCE: `scan: w1_guard.team_scan(S): пусто`, `scan: ok`; `"W8": "STUV"` в `WAVE_TEAMS` есть (`w1_reg_w2.py:15`). Закрыт.

## G10 — `--pre` и `--smoke` только читают
CHECK: строка «только чтение … : True» в pre2.out и smoke.out
EXPECT: True
EVIDENCE: pre2.out — True; smoke.out — True. Закрыт.

## G11 — условия допуска исполнимы на seeds разработки (не допуск)
CHECK: `python3 -W ignore -m models_v2.s18.ws_chk --smoke > <sp>/smoke.out`
EXPECT: печать A-B8/A-B8w/A-NZ/A-SH у S1n, S1c, S2n; справочно W6-Q1/Q2 и мир смещения; числа — в CARD.md разд. 9
EVIDENCE:
- rc 0 (23:22:45–23:23:28), `smoke: ok`.
- B8 / B8w: S1n 0,193 / 0,173 %, S1c 0,194 / 0,173 %, S2n 0,149 / 0,149 %; W6-Q1 0,319 / 0,292 %.
- Доля оракула 0,866 / 0,868 / 0,849; R²_shape 0,844 / 0,847 / 0,825; min sd-доля 0,625 / 0,636 / 0,604.
- Мир смещения: ошибка уровня S +0,070, у W6-Q1 −0,007.
- Таблица — CARD.md разд. 9. Закрыт.

## G12 — допуск: замок до расчёта, повторный запуск отказан до расчёта (на временных путях scratchpad, не W8/S)
CHECK: `python3 -W ignore <sp>/lock_test.py > <sp>/lock.out`, вызов `ws_chk.admit` во временном каталоге: первый раз — с остановкой в первом расчёте, второй раз — с существующим замком
EXPECT: SystemExit «уже есть — … отказан до расчёта», без единого расчёта; ADMIT.json/ADMIT.lock в W8/S не созданы
EVIDENCE:
- rc 0.
- «замок записан до расчёта»; в первом расчёте замок уже есть: True; после исключения замок остался, ADMIT.json не создан.
- Повторный запуск отказан до расчёта; расчётов 1 — только первый.
- В W8/S нет ADMIT.*: True.
- Закрыт.

## G13 — `ws_walk --check` только читает и до регистрации не трогает реальную RV
CHECK: `python3 -W ignore -m models_v2.s18.ws_walk --check > <sp>/walk_check.out`
EXPECT: «ряды W8-S не записаны … синтетике»; OK; rc 0
EVIDENCE: rc 0; строка «ряды W8-S не записаны (до регистрации) — свойство уровня проверяется на синтетике seeds 61700, 61701»; 8 строк свойства (≤ 4,4e-16); OK. Закрыт.

## G14 — документы стадии А: DIFF.md, CARD.md, REG.json (черновик ролей), RISKS.md
CHECK: `ls docs/otchety/harj_struct/W8/S/`; `python3 -I -m json.tool REG.json > <sp>/reg_json.out`
EXPECT: все файлы; REG.json — валидный JSON, ≤ 4 строк, одна main, одна abl
EVIDENCE:
- CARD.md, DIFF.md, GATES.md, REG.json, RISKS.md, SEEDS.md — есть.
- json.tool rc 0; роли main, abl, var, ctrl — 4 строки.
- Закрыт.

## G15 — запись только в свои пути
CHECK: `git status --short models_v2/s18/ws_* docs/otchety/harj_struct/W8/S data/regen/harj_struct/W8`; sha `docs/otchety/harj_x1/CHECKPOINT.json`, `ALL_TRIALS.csv` до/после (<sp>/sha0.txt, sha1.txt)
EXPECT: только `ws_*.py` и `W8/S/*`; `data/regen/harj_struct/W8/S` нет; sha совпадают
EVIDENCE:
- Только `ws_chk.py`, `ws_model.py`, `ws_syn.py`, `ws_walk.py` и `W8/S/`; каталога `data/regen/harj_struct/W8` нет.
- `diff sha0.txt sha1.txt` пуст (88f05f9c… / d59d3932…).
- Закрыт.

## ABANDON
(нет)

## Реестр
закрыто 15 из 15; ABANDON: 0; pending: 0
