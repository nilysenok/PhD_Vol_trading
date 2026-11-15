# GATES — W1 команда C, стадия А (карточка и манифест до счёта), исследователь-разработчик, 15.11.2026 14:48 по `date`

Стадия А: только новизна, `CARD.md`, `REG.json`. Прогнозов, потерь, QLIKE, λ, G на целях t⁺ окна D_M нет. `<sp>` = `/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad/w1/c`.

## G1 — карточка записана и не длиннее 2 страниц (≤ 130 строк)
CHECK: `wc -l docs/otchety/harj_struct/W1/C/CARD.md`
EXPECT: число строк ≤ 130
EVIDENCE: `55 docs/otchety/harj_struct/W1/C/CARD.md` (15.11 14:51)

## G2 — манифест — корректный JSON, team = C, один кандидат, остальные — контроли/диагностика
CHECK: `python3 <sp>/reg_chk.py <корень>` (читает `REG.json`, печатает team, число строк по статусам)
EXPECT: `team C; кандидат 1; контроль 2; диагностика 1; ok`
EVIDENCE: `team C; кандидат 1; контроль 2; диагностика 1; ok`, rc 0 (15.11 14:51; повтор после добавления role/abl — 15.11 15:00, тот же вывод)

## G3 — `card_sha256` в манифесте равен sha256 `CARD.md`
CHECK: тот же `reg_chk.py` (сверяет `hashlib.sha256(CARD.md)` с полем)
EXPECT: `sha ok`
EVIDENCE: `sha ok` (sha256 `ed8cdba5229bc484244d8fe33c62f86b0b32db3302bdd3ba06f5215eea9039d6`), rc 0 (15.11 14:51; повтор 15:00)

## G4 — до регистрации нет ни одного выхода счёта команды C
CHECK: `ls data/regen/harj_struct/W1/C` и `ls models_v2/s18 | grep '^wc_'`
EXPECT: каталога нет или пуст; файлов `wc_*` нет
EVIDENCE: `ls: data/regen/harj_struct/W1/C: No such file or directory`; grep — пусто (15.11 14:51). Код `wc_*` появился после — стадия В по сообщению координатора; выходов по-прежнему нет (G14).

## G5 — адресная проверка новизны: ближайшие прежние названы с путями в карточке (X4/ENS, S-RCK/S-RCKc, S-RA2 seeds, AC/AL, стэкинг V1/V4/W3, bagging_fraction K3)
CHECK: `grep -c "de_e4_core.py\|r_walk.py\|r_loss.py\|AC_DIAG.md\|W2_INVENTORY.md\|lgbfit.py" docs/otchety/harj_struct/W1/C/CARD.md`
EXPECT: ≥ 6
EVIDENCE: `7` (15.11 14:51)

## Стадия В (сообщение координатора «начинайте стадию В», 15.11; записано до первого запуска `wc_chk`)
Код: `models_v2/s18/wc_walk.py`, `models_v2/s18/wc_chk.py`. Потери, QLIKE, λ*, G на целях D_M не печатаются и не сохраняются; выходы в `data/regen/harj_struct/W1/C/` не пишутся.

**Отступление (до выводов).** Карточка (разд. 2) называет вложение «B = 1, w ≡ 1 ⇒ ряд = rck.parquet побитно». Побитно совпадает член (весь кадр `r_walk.assemble`); ряд бэггинга при B = 1 проходит формулу cfg8·exp(ln C − ln cfg8) и отличается от rck в последних битах (5,6·10⁻¹⁶ отн.). Поэтому гейт G6 — с допуском 10⁻¹³, объявленным до первого запуска `--nest`. Карточка не менялась (sha в манифесте).

## G6 — вложение: член с весами 1 = `rck.parquet` побитно (весь кадр); B = 1: s_D = 0, C, X1_R, F — допуск 1e-13 отн.
CHECK: `python3 -W ignore -m models_v2.s18.wc_chk --nest`
EXPECT: `член w ≡ 1 = rck.parquet побитно (весь кадр): True; s_D = 0 во всех месяцах: True`, max отн. ≤ 1e-13, rc 0
EVIDENCE: `член w ≡ 1 = rck.parquet побитно (весь кадр): True; s_D = 0 во всех месяцах: True; B = 1: max отн. |C, X1_R, F − rck| W1-C1 5.6e-16, W1-C1a 5.6e-16, W1-C1b 0.0e+00 (допуск 1e-13)`, rc 0 (15.11 15:06, в составе `--all`)

## G7 — агрегатор (известный ответ)
CHECK: `python3 -W ignore -m models_v2.s18.wc_chk --bag`
EXPECT: `bag: … ok`, rc 0
EVIDENCE: `bag: члены = cfg8 ⇒ cfg8 побитно True; 25 одинаковых ⇒ отн. 2.2e-16, MC 1.3e-16; e^{±δ} ⇒ cfg8, отн. 2.2e-16: ok` (15.11 15:06)

## G8 — веса членов: детерминированы, Poisson(1) на 105 блоках, одни на все месяцы, различны
CHECK: `python3 -W ignore -m models_v2.s18.wc_chk --weights`
EXPECT: `weights: … ok`, rc 0
EVIDENCE: `детерм. True, постоянны в блоке True, блоков 105, среднее 1.023, доля нулей 0.354, различны True, b = 0 — единицы True, отказ n > 2205 True: ok` (15.11 15:06)

## G9 — блоки: обучение членов только из T_k / P, раньше V_k, пул закрыт (все месяцы × 25 членов)
CHECK: `python3 -W ignore -m models_v2.s18.wc_chk --blocks`
EXPECT: `нарушений 0`, rc 0
EVIDENCE: `проверено 5625 пар (член, блок) в активных месяцах; |E_b(T_k)| < 126: 0; нарушений 0` (15.11 15:06)

## G10 — PIT на реальном пути: порча будущего не меняет прошлое; C > 0 и конечен
CHECK: `python3 -W ignore -m models_v2.s18.wc_chk --pit`
EXPECT: три месяца, все `True`, rc 0
EVIDENCE: D = 2024-06-03, 2023-10-02, 2025-09-01 (члены 1, 2): `порча > D — λ*_b, w, G, c, m, θ_b, s_D неизменны: True; порча > конца месяца и RV t⁺ > D — плюс C: True; C > 0, конечен: True` (15.11 15:06)

## G11 — даты, цель, масштаб = rck и пакету
CHECK: `python3 -W ignore -m models_v2.s18.wc_chk --dates`
EXPECT: `True`, sha = пакету, rc 0
EVIDENCE: `окно = rck (d, t_plus, rv) побитно True; n 2198; sha t⁺ / пар = пакету True` (15.11 15:06)

## G12 — архивные входы не изменены; статический скан изоляции
CHECK: `python3 -W ignore -m models_v2.s18.wc_chk --archive`
EXPECT: `ok`, скан `ok`, rc 0
EVIDENCE: `входы команды = снимку w1_guard (1932 файлов): ok; скан w1_guard --team C: ok` (15.11 15:06; первый запуск 15:03 нашёл запись кэша по параметру `work` — переделано на путь scratchpad `w1/c/_part/<ключ>_<члены>`)

## G13 — сторож «реестр до прогона»
CHECK: `python3 -W ignore -m models_v2.s18.wc_chk --guard`
EXPECT: до регистрации — `отказ True … ok`, rc 0
EVIDENCE: `строки W1-C* в реестре False; отказ True (W1-C1: нет в реестре ALL_TRIALS.csv — счёт отказан (реестр до прогона)): ok` (15.11 15:06)

## G14 — сводная проверка только читает
CHECK: `python3 -W ignore -m models_v2.s18.wc_chk --all`
EXPECT: `sha256 W1/C и rck до/после равны: True`, `wc_chk … ok`, rc 0
EVIDENCE: `sha256 W1/C и rck до/после равны: True (1 файлов)`; `wc_chk --weights --bag --dates --guard --archive --blocks --pit --nest: ok`, rc 0; 26 с стенного времени (15.11 15:06)

## Стадии Г–Д (после «зарегистрировано», ключ `S.W1.C.registered`, N 933; гейты записаны после счёта — своя ошибка порядка, CHECK — команды координатора и диагностика карточки разд. 6, объявленная до счёта)

## G15 — сторож пропускает после регистрации; счёт через очередь
CHECK: `wc_chk --guard`; `w1_queue run --team C -- python3 -W ignore -m models_v2.s18.wc_walk --run`
EXPECT: `в реестре True; отказ False`; rc 0; записаны 4 ряда
EVIDENCE: `строки W1-C* в реестре True; отказ False (): ok` (15:17); `W1-C: записано ['W1-C1', 'W1-C1a', 'W1-C1b', 'W1-C1m'], 174 с`, rc 0 (15:20)

## G16 — единый оценщик; его проверка только читает
CHECK: `python3 -W ignore -m models_v2.s18.w1_eval --team C`; `python3 -W ignore -m models_v2.s18.w1_eval --check C`
EXPECT: таблицы записаны, статус «посчитано, предварительно»; `W1 eval --check: ok`, rc 0
EVIDENCE: `таблицы записаны (EVAL_TABLE.csv, EVAL_STATS.csv, EVAL_YEARS.csv, EVAL_CHANGE.csv), статус «посчитано, предварительно»`, rc 0; `H-C1 Δ +0.0431 %, p Холма N 1 … W1 eval --check: ok`, rc 0 (15:22)

## G17 — диагностики I1–I3 и правило ответа; файл = пересчёту; скан изоляции
CHECK: `python3 -W ignore -m models_v2.s18.wc_diag --check`; `python3 -W ignore -m models_v2.s18.w1_guard --team C`
EXPECT: `ok, файл = пересчёту`; `team C: ok`; rc 0
EVIDENCE: `wc_diag --check: ok, файл = пересчёту`, rc 0; `team C: ok`, rc 0 (15:22; первый скан нашёл `to_csv` в StringIO — переписано на строку)

## ABANDON (только с причиной; гейт не удалять и не переписывать)

## Реестр
закрыто 17 из 17; ABANDON: 0; pending: 0
