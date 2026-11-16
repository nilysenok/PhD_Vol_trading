# GATES — W6 роль S (план статистика волны W6, команда Q), arhitektor, 16.11.2026 (по `date`: начало 15:16:00, план 15:20:23, проверки 15:17–15:22:24)

`<sp>` = `/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad/w6/stat`; копия дерева — `<sp>/root` (код, CHECKPOINT, ALL_TRIALS, планы W4/W5/W6, `W6/Q/{REG.json,CARD.md}` — копии; `data/regen/harj_struct/{R,RD,W1,W3,W4,W5}` — ссылки только для чтения). План: sha256 `fae0b282963862cec2d9cca3f7e600702d27ed066b9540eec9338f02f5c91a47` (боевой = копия).

Своя ошибка: в команде чтения (`ls`, 15:16) использован `2>&1` — запрет поручения; команда только читала.

## G1 — план до регистрации Q и любого прогноза Q на D_M
CHECK: `grep -c '"S.W6' docs/otchety/harj_x1/CHECKPOINT.json`; `ls data/regen/harj_struct | grep -c W6`
EXPECT: 0; 0
EVIDENCE: 15:20:23 и 15:22:24 — 0 и 0

## G2 — база N = N W5; чужих ключей выше базы нет
CHECK: `cd <sp>/root && python3 -W ignore <sp>/chk_w6.py` (`<sp>/chk_w6_base.txt`)
EXPECT: `S.W5.P.registered` n 1022 / n_wide 3749; список ключей вне `S.W6.*` с n > 1022 или n_wide > 3749 пуст; 0 ключей `S.W6.*`
EVIDENCE: rc 0; «REG S.W5.P.registered n 1022 n_wide 3749 n_base 1011»; «…: []»; «ключей S.W6.*: 0»

## G3 — `W6-SAVED:` сверены с parquet
CHECK: тот же `chk_w6.py`
EXPECT: W1-A 0.213957, W4-O1a 0.213579, W5-P1 0.212582, W5-P1s 0.212578, W5-P2 0.210616, W3-K1a 0.214686; 2198 дат; rv = S-RCK побитно
EVIDENCE: 0.213956907245 / 0.213578937828 / 0.212582451365 / 0.212578166216 / 0.210616077966 / 0.214685520298; n 2198; «rv==rck True» ×6; 24.02.2022 — t⁺ строка 1046 (5,841 % потерь S-RCK)

## G4 — машинные строки по одной, с начала строки
CHECK: `grep -c "^W6-$t:" W6_STAT_PLAN.md`, t ∈ N, TEAMS, SAVED, OPT
EXPECT: 1, 1, 1, 1
EVIDENCE: 1, 1, 1, 1 (15:22)

## G5 — оценщик читает план без правки кода (копия)
CHECK: `cd <sp>/root && W1_TMP=<sp>/tmp OMP_NUM_THREADS=1 python3 -W ignore -m models_v2.s18.w1_eval --wave W6 --self-test` (`<sp>/selftest_W6.txt`)
EXPECT: rc 0; отказы плана 6 из 6; отказы входов 10 из 10; реальные 6 сохранённых каналов; «ok»
EVIDENCE: rc=0; «6 из 6»; «10 из 10»; синтетика «Q: N 1026 / 3757»; реальные W1-A 0.213957, W4-O1a 0.213579, W5-P1 0.212582, W5-P1s 0.212578, W5-P2 0.210616, W3-K1a 0.214686; «W6 eval --self-test: ok»

## G6 — регистратор читает `W6-N:` (копия)
CHECK: `cd <sp>/root && python3 -W ignore -m models_v2.s18.w1_reg --wave W6 Q --dry-run --demo` (`<sp>/reg_dry_W6.txt`)
EXPECT: rc 0; N 1026 / 3757; копия не тронута
EVIDENCE: rc=0; «n_base 1022, n_wide_base 3749 -> N 1026, N_wide 3757»; «10 отказов до записи … True -> ok»; sha CHECKPOINT/ALL_TRIALS копии до и после — равны

## G7 — роли `REG.json`: регистратор и оценщик
CHECK: `cd <sp>/root && python3 -W ignore <sp>/roles_chk.py <каталог REG>` для реального `W6/Q` (копия) и для `<sp>/alt` (форма разд. 2 плана)
EXPECT: реальный — регистратор принимает, `gen_bad` не пуст (две abl) — находка; alt — регистратор принимает, `gen_bad` пуст, семейство = разд. 3 плана
EVIDENCE: реальный: «регистратор: принято … 3242934a73a8», «gen_bad: ['нужна ровно одна своя строка abl, есть 2']»; alt (`<sp>/roles_alt_final.txt`): «принято … c1986424f042», «gen_bad: []», FAM 14 строк (H-Q1, H-Q2, H-QK2, H-QK3, H-Q1c1 = Q1|Q1L, H-Q1c2 = Q1|Q1e, 8 строк Q2 против S-RCK, P2, K2, K3, P1, W4-O1a, W1-A, S-RCD), REF 10 строк Q1; «H-X1, H-X2 = ('H-Q1', 'H-Q2')»; `diff` с первым прогоном — ALT_SAME

## G8 — боевое дерево только читалось
CHECK: sha `CHECKPOINT.json`, `ALL_TRIALS.csv` 15:16 и 15:22:24; `w1_eval --wave W5 --check`, `--wave W6 --check`
EXPECT: sha равны (285367e1…, bce76438…); rc 0 «ok» ×2
EVIDENCE: равны; W5 rc 0 «W5 eval --check: ok»; W6 rc 0 «нет команд…», «W6 eval --check: ok»; `REG.json` Q не тронут (3242934a…); `git status` — только новые файлы W6

## G9 — содержание по поручению (РУЧНОЙ — проверка текста)
CHECK: РУЧНОЙ — `W6_STAT_PLAN.md`
EXPECT: каждый пункт поручения имеет раздел
EVIDENCE: `w6-plan-1` — шапка; синтетика вне N, раскрытие — разд. 0; база 1022 / 3749, R 4, машинные строки — разд. 6; семейство / справочные с Бонферрони, гипотезы Q1|S-RCK, Q1|P1, Q2|P2, Q1|Q1L, Q1e, K2/K3 на 10 % — разд. 3; 24.02.2022 в основной оценке, вклад — диагностика разд. 4; кандидаты по W2 разд. 6 с оговоркой — разд. 7; пороги прежних волн — шапка, разд. 5

## ABANDON
нет

## Реестр
закрыто 9 из 9 (G9 — ручной); ABANDON: 0; pending: 0. Открыт вопрос координатору (❓ 1 плана: форма `REG.json` до регистрации) — блокирует регистрацию.
