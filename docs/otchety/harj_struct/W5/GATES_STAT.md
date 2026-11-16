# GATES — W5 роль S (план статистика волны W5, команда P), arhitektor, 16.11.2026 (по `date`: гейты 13:27, план 13:27:54, проверки 13:29–13:31:08)

`<sp>` = `/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad/w5/stat`; копия дерева — `<sp>/root` (код, CHECKPOINT, ALL_TRIALS, планы W4/W5, `W5/P/{REG.json,CARD.md}` — копии; `data/regen/harj_struct/{R,RD,W1,W3}` — ссылки только для чтения). План: sha256 `bc2039b2085fa838a1fc1564362e89539fbb1ea996be30976d80516b7f42ff73` (боевой = копия).

## G1 — план записан до регистрации P и до любого прогноза P на D_M
CHECK: `grep -c '"S.W5' docs/otchety/harj_x1/CHECKPOINT.json`; `ls data/regen/harj_struct | grep -c W5`
EXPECT: 0; 0
EVIDENCE: 13:27:54 (запись плана) — 0 и 0; 13:30:14 и 13:31:08 — 0 и 0

## G2 — база N = N W4 по CHECKPOINT; чужих ключей выше базы нет
CHECK: `python3 -W ignore <sp>/chk_base.py "$PWD"` (вывод `<sp>/chk_base_final.txt`)
EXPECT: `S.W4.O.registered` n 1011 / n_wide 3727; список ключей вне `S.W5.*` с n > 1011 или n_wide > 3727 пуст; 0 ключей `S.W5.*`
EVIDENCE: rc 0; «REG S.W4.O.registered n=1011 n_wide=3727 n_base=1005 rows=4»; «… с n > 1011 или n_wide > 3727: []»; «ключей S.W5.*: 0»

## G3 — сохранённые ряды `W5-SAVED:` сверены с parquet
CHECK: тот же `chk_base.py`
EXPECT: W1-A 0.213957, W3-K1 0.214039, W3-K1a 0.214686, W3-K1d 0.215614 (6 знаков), 2198 дат, rv = S-RCK побитно
EVIDENCE: W1-A 0.213956907245, W3-K1 0.214039164816, W3-K1a 0.214685520298, W3-K1d 0.215613693021; n=2198 у всех; «rv==rck:True» ×4; sha `6dc5a72b…`, `41941b32…`, `d5facff4…`, `f7937796…`; просмотр 0.212582451365 (к W3-K1a −0,9796 %)

## G4 — машинные строки: ровно по одной, с начала строки
CHECK: `grep -c "^W5-$t:" W5_STAT_PLAN.md` для t ∈ N, TEAMS, SAVED, OPT
EXPECT: 1, 1, 1, 1
EVIDENCE: 1, 1, 1, 1 (13:30:50)

## G5 — оценщик читает план без правки кода (копия)
CHECK: `cd <sp>/root && W1_TMP=<sp>/tmp OMP_NUM_THREADS=1 python3 -W ignore -m models_v2.s18.w1_eval --wave W5 --self-test` (вывод `<sp>/selftest_W5_final.txt`)
EXPECT: rc 0; «разбор плана — отказы 6 из 6»; «отказы входов 10 из 10»; реальные W1-A 0.213957 и W3-K1 0.214039; «W5 eval --self-test: ok»
EVIDENCE: rc=0; «отказы 6 из 6»; «отказы входов 10 из 10»; синтетика «P: N 1022 / 3749»; реальные W1-A 0.213957, W3-K1 0.214039, W3-K1a 0.214686, W3-K1d 0.215614; «W5 eval --self-test: ok»

## G6 — регистратор читает `W5-N:` (копия)
CHECK: `cd <sp>/root && python3 -W ignore -m models_v2.s18.w1_reg --wave W5 P --dry-run --demo` (вывод `<sp>/reg_dry_W5_final.txt`)
EXPECT: rc 0; N 1022 / 3749; боевые файлы копии не тронуты
EVIDENCE: rc=0; «n_base 1011, n_wide_base 3727 -> N 1022, N_wide 3749»; «10 отказов до записи … боевые файлы не тронуты: True -> ok»; sha CHECKPOINT/ALL_TRIALS копии до и после — равны (первый прогон 13:29)

## G7 — семейство по реальному `W5/P/REG.json` функциями оценщика совпадает с разд. 3 плана; правила ролей не нарушены
CHECK: `cd <sp>/root && python3 -W ignore <sp>/fam.py` (вывод `<sp>/fam_W5_final.txt`, `diff` с первым прогоном)
EXPECT: `gen_bad` пуст; строки семейства: H-P1 (P1|P2), H-P2 (P1|S-RCK), H-PK2, H-PK3, H-P1c1 (P1|P1e), H-Pv1 (P1s|S-RCK), H-P:W5-P1s|W5-P1; справочные — P1 против S-RCD, W1-A, X1, W5-G, K1, W3-K1, W3-K1a, W3-K1d; P2 против S-RCK
EVIDENCE: rc=0; «gen_bad []»; FAM — ровно 7 строк, как ожидалось; REF — 9 строк, как ожидалось; «H-X1, H-X2 = ('H-P1', 'H-P2')»; m_wave 2, srck_ref False; `diff` — «FAM_SAME»

## G8 — боевое дерево и W1–W4 не изменены
CHECK: sha256 `CHECKPOINT.json`, `ALL_TRIALS.csv` 13:27 и 13:31:08; `OMP_NUM_THREADS=1 python3 -W ignore -m models_v2.s18.w1_eval --wave W4 --check`; то же `--wave W5 --check`
EXPECT: sha равны (30b8f47e…, 7fee4bdc…); rc 0, «W4 eval --check: ok»; rc 0, «W5 eval --check: ok»
EVIDENCE: sha равны (`30b8f47e4a73…`, `7fee4bdca1cf…` в обоих замерах); W4 rc=0 «W4 eval --check: ok»; W5 rc=0 «нет команд с таблицами или ключом оценки», «W5 eval --check: ok». `git status` в W5 — только новый каталог (`??`), код не менялся

## G9 — содержание по поручению (РУЧНОЙ — проверка текста)
CHECK: РУЧНОЙ — `W5_STAT_PLAN.md`
EXPECT: каждый пункт поручения имеет раздел
EVIDENCE: формат `w5-plan-1` — шапка; просмотр, независимость, 7 просмотров в N — разд. 0, 6; главная метрика, сравнения W1-A / S-RCK / S-RCD / K2 / K3, DM NW-8, бутстрап 10 000 / 20, p сырой и Холм раздельно — разд. 1, 3, 5; гипотезы (нелинейность — Бонферрони N; P2|P1 — обратным знаком H-P1; P1s|P1 — семейство; P1e — семейство; уровень/форма — справочно) — разд. 3, 4; B8 и «рекорд» — правила вердикта разд. 7; пороги прежних волн не менялись — шапка, разд. 5

## ABANDON
нет

## Реестр
закрыто 9 из 9 (G9 — ручной); ABANDON: 0; pending: 0
