# GATES — BOOST-CMP (Ж-277): W1-A1, S-RCK, S-RCD против K2 (XGBoost) и K3 (LightGBM) по сохранённым прогнозам, arhitektor (отдельный статистик), 16.11.2026 02:50 по `date`

`<sp>` = `/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad/boost_cmp`. Все команды — из корня репозитория `/Users/nilysenok/Desktop/Старое/PhD_Vol_trading`.

Поправка до первого запуска любого CHECK: `python3 -I <sp>/…` читать как `python3 -W ignore <sp>/…` (в режиме `-I` не виден пользовательский site с numpy); в G4 полей сверки 54 (9 × 6), а не 48 — EXPECT уточнён ниже. Гейты не удалялись. Последний прогон всех CHECK — 16.11.2026 03:01–03:02 по `date`, после финальной генерации документа.

## G1 — раздел «Протокол» записан и снят (sha256) до расчёта; после снимка не менялся
CHECK: python3 -W ignore <sp>/snap.py --check
EXPECT: `snap ok`: sha256 текущего раздела между `PROTOCOL-BEGIN`/`PROTOCOL-END` = sha256 снимка; время снимка (из `<sp>/snap.log`) раньше времени старта расчёта (из `<sp>/calc.log`); rc 0
EVIDENCE: `snap ok sha 86d13901fc16564c67777346509eb92cfada552c9901ef03a7804c0515339760; снимок 2026-11-16 02:54:38; расчёт 2026-11-16 02:56:25`; rc 0

## G2 — входы и чужие файлы не изменены (sha256 до и после)
CHECK: python3 -W ignore <sp>/sha_inputs.py --compare <sp>/sha_before.txt
EXPECT: `sha ok N files` — все входные parquet, CHECKPOINT.json, ALL_TRIALS.csv, сверочные таблицы S_R_STATS / S_RCD_STATS / W1-A EVAL_* совпадают побитно; rc 0
EVIDENCE: `sha ok 32 files` (10 parquet входов, календарь W5, CHECKPOINT.json, ALL_TRIALS.csv, 9 сверочных документов/таблиц, 10 модулей кода); rc 0

## G3 — даты D_M: 2198 пар, sha списка t⁺ и пар = пакету; d, t_plus, rv всех трёх рядов и окна K побитно = rck
CHECK: python3 -W ignore <sp>/chk.py dates
EXPECT: `dates ok 2198 09e01f40… eac29f43…`; rc 0
EVIDENCE: `dates ok 2198 09e01f40… eac29f43… (d, t_plus, rv побитно = rck — проверено w1_eval_cfg.frame / real_controls)`; rc 0

## G4 — воспроизведение записанных чисел: QLIKE, Δ, lo90, hi90, p_boot, dm_stat, p_dm, p_dm_lag5 всех 6 пар = W1/A/EVAL_STATS (ref|W1-A1|K2, K3), S_R_STATS (S-RCK|K2, K3), S_RCD_STATS (S-RCD|K2, K3) в записанных 12 значащих цифрах; QLIKE K2, K3 и Δ W1-A1 = W1/A/EVAL_TABLE
CHECK: python3 -W ignore <sp>/chk.py repro
EXPECT: `repro ok 6 pairs, 54 fields + table 6 + line_final 6`, максимум |разн.| ≤ 1e-11 относительно (12 значащих цифр записи); rc 0
EVIDENCE: `repro ok 6 pairs, 54 fields + table 6 + line_final 6 max rel diff 0` (побитно); rc 0

## G5 — Холм воспроизводит записанный p Холма своих этапов (S-RCK: 8 строк S_R_STATS, N = 846; S-RCD: 6 строк S_RCD_STATS, N = 858) и N берётся из своих ключей регистрации
CHECK: python3 -W ignore <sp>/chk.py holm
EXPECT: `holm ok`: p_holm_N S_R_STATS и S_RCD_STATS воспроизведены (12 значащих цифр); N: S.R.registered 846, S.RCD.registered 858, S.W1.A.registered 933 / 3571, S.RR.registered 885 / 3475; rc 0
EVIDENCE: `holm ok: S_R_STATS (N 846) и S_RCD_STATS (N 858) воспроизведены; ключи {'S.R.registered': (846, 3397), 'S.RCD.registered': (858, 3421), 'S.W1.A.registered': (933, 3571), 'S.RR.registered': (885, 3475)}`; rc 0

## G6 — состав N = 933: 885 (база, S.RR.registered) + 48 (резерв 8 × 6); сумма rows всех S.W1.*.registered; цепочка n ключей S.*.registered не убывает
CHECK: python3 -W ignore <sp>/chk.py family
EXPECT: `family ok`: 885 + 48 = 933; Σ rows W1 = значение в CSV (строки kind=family); цепочка ключей монотонна; rc 0
EVIDENCE: `family ok 885 + 48 = 933; Σ rows W1 = 17 (из 5 команд); цепочка 21 ключей по времени монотонна: True; ALL_TRIALS строк 185 (W1-* 17)`; rc 0

## G7 — тождество разложения по периодам: Σ c_p = Δ на D_M (и по половинам) для всех 6 пар
CHECK: python3 -W ignore <sp>/chk.py identity
EXPECT: `identity ok`, максимум зазора ≤ 1e-10; rc 0
EVIDENCE: `identity ok max gap 6e-12`; rc 0

## G8 — известный ответ и мутации функций расчёта (синтетика): d̄, HAC-SE = √nw_variance, p одностороннее, порог d̄; мутанты «знак d перевёрнут», «лаг 5 вместо 8», «Холм N = 6» ловятся
CHECK: python3 -W ignore <sp>/chk.py selftest
EXPECT: `selftest ok, 3 mutants caught`; rc 0
EVIDENCE: `selftest ok, 3 mutants caught` (аналитический ответ: d_t = −a + e·(−1)^t, SE² по Бартлетту с лагом 8 — до 1e-12); rc 0

## G9 — выводы (а)–(в) и строки «чего не хватает» выведены механически из CSV по правилу протокола
CHECK: python3 -W ignore <sp>/chk.py verdict
EXPECT: `verdict ok 3 series`: пересчёт правил из чисел CSV совпадает с колонками вердиктов; rc 0
EVIDENCE: `verdict ok 3 series`; rc 0

## G10 — документ против таблицы: числовые разделы BOOST_CMP.md совпадают с генератором из BOOST_CMP.csv; подменённое число ловится
CHECK: python3 -W ignore <sp>/chk_doc.py
EXPECT: `doc ok` и `mutant caught`; rc 0
EVIDENCE: `doc ok | mutant caught`; rc 0 (прогон 03:02 после последней генерации)

## G11 — запись только в свои файлы: в отслеживаемом дереве и data/regen изменений нет, кроме BOOST_CMP.md, BOOST_CMP.csv, GATES_BOOST_CMP.md
CHECK: git status --porcelain docs/otchety/harj_struct docs/otchety/harj_x1 models_v2 data/regen/harj_struct
EXPECT: только `?? docs/otchety/harj_struct/BOOST_CMP.csv`, `?? docs/otchety/harj_struct/BOOST_CMP.md`, `?? docs/otchety/harj_struct/GATES_BOOST_CMP.md` сверх состояния до работы (`<sp>/git_before.txt`)
EVIDENCE: вывод = `<sp>/git_before.txt` (4 строки: каталоги целиком `??`) — команда не различает файлы: каталоги в рабочей копии не отслеживаются. См. ABANDON G11 и G11b.

## G11b — запись только в свои файлы (замена G11)
CHECK: grep -n "write_text\|open(\|to_csv(\|to_parquet\|\.write(" <sp>/*.py ; find docs/otchety/harj_struct docs/otchety/harj_x1 data/regen/harj_struct models_v2 -type f -newer <sp>/sha_before.txt -not -path "*/__pycache__/*"
EXPECT: в скриптах запись только в `BOOST_CMP.csv` (calc.py), `BOOST_CMP.md` (gen_doc.py) и файлы `<sp>`; среди изменённых после начала работы файлов мои — только три выхода; прочие — чужие процессы (не из моих скриптов)
EVIDENCE: запись: `calc.py:63–64` (`<sp>/calc.log`), `calc.py:106` (`BOOST_CMP.csv`), `snap.py:28,30` (`<sp>`), `gen_doc.py:159` (`BOOST_CMP.md`), `sha_inputs.py:44–45` (`<sp>`). Изменены после начала: `BOOST_CMP.csv`, `BOOST_CMP.md`, `GATES_BOOST_CMP.md` (мои) и чужие — `data/regen/harj_struct/W1/.slots/slot0.lock`, `W1/queue.log` (очередь инженера), `docs/otchety/harj_struct/W2/{G,H,J}/{CARD,GATES,REG}.md|json`, `W2/GATES_INFRA_S.md`, `W2/W2_INFRA.md`, `models_v2/s18/w1_eval_syn.py` (команды W2 и статистик W2; мои скрипты эти пути не открывают на запись). Проверка ручная в части атрибуции чужих файлов.

## ABANDON (только с причиной; гейт не удалять и не переписывать)
ABANDON: G11 — `git status` по этим путям показывает только неотслеживаемые каталоги целиком (`?? docs/otchety/harj_struct/` и т. д.), поэтому наблюдаемый результат «только три мои файла» им не проверяется; заменён гейтом G11b.

## Реестр
закрыто 11 из 12 (G1–G10, G11b); ABANDON: 1 (G11, заменён G11b); pending: 0
