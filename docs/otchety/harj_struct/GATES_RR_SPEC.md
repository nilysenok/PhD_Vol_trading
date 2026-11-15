# GATES — S-RR-SPEC (Ж-273): менее шумная цель обучения процедуры R (реализованный диапазон баров M10 SBER) — новизна по коду, предусловие до 2018, спецификация, листы; arhitektor, 15.11.2026

Задание: `docs/zadaniya/2026-11-15_rr_arhitektor.md`; блок владельца: `docs/zadaniya/2026-11-15_harj_next_blok.md` (Ж-273).
Только чтение репозитория. Расчёты — скриптами-файлами в scratchpad, только бары SBER до 2017-12-29 и RV K1 с t⁺ ≤ 2017-12-29; без целей t⁺ окна D_M, без прогнозов гибрида; реестр, CHECKPOINT, `rck.parquet`, модули `S.AC.FREEZE` не трогаются.
Владение: `S_RR_SPEC.md`, `RR_AUDIT.md`, этот файл, `GATES_RR.md`.
Обозначения: `R=/Users/nilysenok/Desktop/Старое/PhD_Vol_trading`, `H=$R/docs/otchety/harj_struct`, `S=/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad/rr`.
Гейты записаны в 12:26:37 по `date`, до работы. Снимок до работы (12:25:03): `$S/sha_before.json` (CHECKPOINT.json, ALL_TRIALS.csv, rck.parquet, RD/*.parquet, модули R/CM/RD, `daily.py`, sha статуса отслеживаемых файлов git). Префикс RR свободен на 12:26:24: нет `S_RR_*`, `RR_*`, `models_v2/s18/rr*`, `tests/test_s18_rr*`, `data/regen/harj_struct/RR/`, строк `S-RR*` в реестре, ключей `S.RR.*` (класс № 182 а).
Порядок: раздел 1 `RR_AUDIT.md` (код) → раздел 2 (правило предусловия) со временем по `date` → снимок `$S/rule_snap.py` (sha256, время — EVIDENCE G0) → только потом расчёт `$S/rr_pre.py` → `$S/pre.json` → раздел 3 → `S_RR_SPEC.md`.
EVIDENCE записаны в 12:32:50 по `date` (прогоны CHECK 12:30:21–12:32:44). Гейты, CHECK и EXPECT не менялись. **Стоп по поручению после G1** («дубль по роли — стоп, ответ дирижёру»): G0, G3–G5, G7–G10 — ABANDON.

## G0 — снимок правила предусловия снят до расчёта
CHECK: python3 $S/rule_snap.py --show
EXPECT: sha256 и время снимка; `pre.json` в момент снимка не было
EVIDENCE: ABANDON: G0 стоп по дублю роли (G1); правило П1/П2 не объявлялось, `rule_snap.py` и `pre.json` не созданы.

## G1 — новизна по роли: во всех местах, где задаётся цель обучения R и прежних поправок C (r_loss, cm_model, rd_model, a_model, V6-5, S-CKA, HARQ, b10, iv, am/al/ac/ta через r_walk), цель — RV t⁺ (`rv`), мерой по диапазону нигде не заменялась; все модули, читающие high/low баров, перечислены с ролью (признак / диагностика / тест)
CHECK: python3 $S/chk_novelty.py
EXPECT: «range as target: 0», «unlisted high/low modules: []», «target sites ok N/N», код 0
EVIDENCE: НЕ ПРОЙДЕН (основание стопа). 12:31:40, вывод `$S/o_novelty.txt`: `target sites ok 20/20`; `high/low modules in models_v2: 22; listed 22; unlisted high/low modules: []`; `unclassified range×target files: []`; **`range as target: 1 ['scripts/analysis/d17_f.py']`**; `range as target inside hybrid (models_v2): 0 []`; rc=1. Найдено: глава 3, Д17 F, вариант `tgt_pk` — обучение на ln RRV_PK, оценка по RV (`RR_AUDIT.md` разд. 2).

## G2 — определение RV цели взято из кода и воспроизводит K1: RV по `daily.build_daily` из баров SBER ≤ 2017-12-29 совпадает с `rv` k1.parquet на всех 252 парах t⁺ 2017
CHECK: python3 $S/chk_rvdef.py
EXPECT: «rv def ok 252/252», max отн. отклонение ≤ 1e-12, код 0
EVIDENCE: 12:30:57: `pairs t+ <= 2017-12-29: 252; t+ 2017-01-03…2017-12-29`, `max rel dev 0.000e+00`, `rv def ok 252/252`, rc=0.

## G3 — проверка сдвига Д1 (первая строка раздела 3): corr(ln RR*_{t+s}, ln RV_t), s ∈ {−2, −1, 0, +1}, максимум при s = 0
CHECK: python3 $S/chk_pre.py --shift
EXPECT: «shift argmax 0», код 0
EVIDENCE: ABANDON: G3 стоп по дублю роли (G1); ряд RR не строился.

## G4 — предусловие П1 посчитано по объявленному правилу, вердикт выведен кодом из `pre.json`
CHECK: python3 $S/chk_pre.py --p1
EXPECT: строки П1a, П1b с числами и итогом «П1 истинно» или «П1 ложно», совпадающим с разделом 3 `RR_AUDIT.md`; код 0
EVIDENCE: ABANDON: G4 стоп по дублю роли (G1); П1 не считалось.

## G5 — предусловие П2 (стабильность ĉ) посчитано, вердикт выведен кодом
CHECK: python3 $S/chk_pre.py --p2
EXPECT: строка П2 с числами и итогом, совпадающим с разделом 3; код 0
EVIDENCE: ABANDON: G5 стоп по дублю роли (G1); П2 не считалось.

## G6 — алгебра вложения: постоянный множитель цели не меняет потерю R (c, m по T) — основание переопределить S-RRKl
CHECK: python3 $S/chk_const.py
EXPECT: «const shift cancels: max |ΔL| ≤ 1e-12», код 0
EVIDENCE: 12:31: `L base 0.253019726015; max |ΔL| const k 0.000e+00; |ΔL| slow multiplier 1.723e-02`, `const shift cancels: max |ΔL| ≤ 1e-12; slow shift does not cancel: True`, rc=0.

## G7 — числа `RR_AUDIT.md` и `S_RR_SPEC.md` (предусловие, ĉ, корреляции) воспроизводятся из `pre.json`
CHECK: python3 $S/chk_nums.py
EXPECT: «nums ok N/N», «missing []», код 0
EVIDENCE: ABANDON: G7 стоп по дублю роли (G1); `pre.json` нет. Числа `RR_AUDIT.md` взяты из выводов G1, G2, G6 и `docs/otchety/d17_f/itog.csv` (строки 5, 10, 17, 23, 29, 37).

## G8 — спецификация полна: формула цели, правила баров, ряды S-RRK / S-RRKl / S-RRKp / S-RRD и вложения, главный контраст, критерии, Холм с N своей регистрации, RR-DEC, синтетика и мутации (ĉ с будущим, оценка по RR, цель t⁺ во входах, ĉ не применён, перестановка через год / с переносом, S-RRK ≠ S-RCK при y* ≡ y, № 103, 178, реестр после прогона, `--check` пишет), листы, время
CHECK: python3 $S/chk_spec.py
EXPECT: «spec ok N/N», «missing []», код 0
EVIDENCE: ABANDON: G8 стоп по дублю роли (G1); `S_RR_SPEC.md` не создан.

## G9 — `GATES_RR.md` содержит лист на каждый лист раздела «Листы» `S_RR_SPEC.md`, у каждого гейта CHECK/EXPECT/EVIDENCE (pending)
CHECK: python3 $S/chk_gates_rr.py
EXPECT: «leaves ok N/N», код 0
EVIDENCE: ABANDON: G9 стоп по дублю роли (G1); `GATES_RR.md` не создан.

## G10 — оценка времени счёта опирается на замер прошлых прогонов (S-RCK 7 с, `S_R_REPORT.md:256`; S-RCD — из отчёта/логов)
CHECK: grep -n "S-RCK | 3750 | 7" $H/S_R_REPORT.md
EXPECT: строка таблицы времени S-RCK
EVIDENCE: ABANDON: G10 стоп по дублю роли (G1); оценки времени в спецификации нет. Справочно: CHECK в 12:32:44 — `255:| S-RCK | 3750 | 7 |` (строка 255, не 256, как записано в заголовке гейта).

## G11 — только чтение: охраняемые файлы и статус отслеживаемых файлов git не изменились (кроме файлов владения, они не отслеживаются до коммита)
CHECK: python3 $S/snap.py --out $S/sha_after.json --cmp $S/sha_before.json
EXPECT: «DIFF none», код 0
EVIDENCE: 12:32:44: `DIFF none`, rc=0 (15 файлов + sha статуса отслеживаемых файлов git).

## Реестр (до стопа, история)
закрыто 3 из 12 (G2, G6, G11); не пройден 1 (G1 — дубль, основание стопа); ABANDON 8 (G0, G3, G4, G5, G7, G8, G9, G10). Статус — передача.

---

# Продолжение по решению дирижёра (12:36, сообщение дирижёра): «продолжать S-RR»; гейты продолжения — отдельными строками (P0…P11; в первой записи заголовка опечатка «P0…P12», гейтов 12), записаны в 12:35:28 по `date`, до работы продолжения. EVIDENCE — прогон всех CHECK 12:48:06–12:48:07, запись 12:48:12; гейты, CHECK и EXPECT не менялись

Порядок: `RR_AUDIT.md` разд. 1 (Д17 F первым пунктом, вердикт дирижёра) → разд. 2 (правило П1/П2, три меры) со временем по `date` → `$S/rule_snap.py` → `$S/rr_pre.py` → `$S/pre.json` → разд. 3 → при «П1 истинно» `S_RR_SPEC.md`, `GATES_RR.md`; при «ложно» — стоп.

## P0 — Д17 F раскрыт первым пунктом раздела новизны с числами и строками `itog.csv`; вердикт — формулировкой дирижёра
CHECK: python3 $S/chk_audit.py --novelty
EXPECT: «novelty first item D17F ok», «itog rows 5,10,17,23,29,37 ok», «verdict text ok», код 0
EVIDENCE: `first subsection: ### 1.1. Роль испытана вне гибрида: глава 3, Д17 F, вариант `tgt_pk` — проиграл -> True`, `itog rows bad: []`, `novelty first item D17F ok`, `itog rows 5,10,17,23,29,37 ok`, `verdict text ok`, rc=0 (`$S/o_p0.txt`)

## P1 — снимок правила предусловия (раздел 2) снят до расчёта
CHECK: python3 $S/rule_snap.py --show
EXPECT: sha256 и время снимка; `pre.json` и `rr_pre.py` в момент снимка не было
EVIDENCE: правило записано 12:35:59; снимок `snapshot written 2026-11-15 12:37:24.712975; sha256 726aed54a0bbe8fdd5d1fdebed26968105f450acf5cd0a35710bdf75474fcb7b; bytes 6249; pre.json existed: False; rr_pre.py existed: False`; расчёт — 12:38:18; `--show` 12:48: `unchanged: True`, rc=0

## P2 — проверка сдвига Д1 для RR0* и RR1*: argmax_s corr(ln X*_{t+s}, ln RV_t), s ∈ {−2, −1, 0, +1}, равен 0 (первая строка раздела 3)
CHECK: python3 $S/chk_pre.py --shift
EXPECT: «shift argmax RR0 0», «shift argmax RR1 0», код 0
EVIDENCE: `shift RR0 corr {'-2': 0.5471, '-1': 0.66, '0': 0.9525, '1': 0.6958}`, `shift argmax RR0 0`, `shift RR1 corr {'-2': 0.5465, '-1': 0.6588, '0': 0.954, '1': 0.6957}`, `shift argmax RR1 0`, rc=0

## P3 — П1 (три меры: RV, RR0 без гэпов, RR1 с гэпами) посчитано по правилу; вердикт выведен кодом из `pre.json`
CHECK: python3 $S/chk_pre.py --p1
EXPECT: строки П1a, П1b с числами и «П1 истинно» или «П1 ложно», совпадающим с разделом 3; код 0
EVIDENCE: `набор: n 652, d 2015-06-03…2017-12-28`; `П1a шум: ν RV 0.2296, RR1 0.1158, RR0 0.1136; 90% (ν_RV − ν_RR1) [0.0868; 0.1496]; годы … 2015 0.2724/0.1522; 2016 0.2277/0.1495; 2017 0.2478/0.0729 -> True`; `П1b персистентность: ρ RV 0.6323, RR1 0.6590, RR0 0.6606; 90% (ρ_RR1 − ρ_RV) [0.0129; 0.0405]; годы … 2015 0.5642/0.5787; 2016 0.6340/0.6564; 2017 0.5719/0.6064 -> True`; `П1 истинно` (= разд. 3), rc=0

## P4 — П2 (стабильность ĉ) и справочная доля дневной части ln(RR1*/RV) посчитаны; вердикт П2 выведен кодом
CHECK: python3 $S/chk_pre.py --p2
EXPECT: строки П2, «daily share» с числами, совпадающими с разделом 3; код 0
EVIDENCE: `П2: годовые средние ln ĉ {'2015': -0.0726, '2016': -0.0767, '2017': -0.0792}; sd 0.0034 (≤ 0,10); max |Δ21 ln ĉ| 0.0260 (≤ 0,10); ĉ 0.9090…0.9417 -> П2 истинно`; `daily share var(e)/var(ln RR1*/RV) 1.0082; var ln(RR1*/RV) 0.03145; s_d среднее 0.0305, sd 0.0163`, rc=0

## P5 — расчёт читал только бары ≤ 2017-12-29 и не читал прогнозов гибрида и рядов D_M
CHECK: python3 $S/chk_pre.py --inputs
EXPECT: «max bar begin ≤ 2017-12-29 18:40», «files read: bars SBER only», код 0
EVIDENCE: `max bar begin 2017-12-29 18:40:00 ≤ 2017-12-29 18:40`; `files read: [… bars_10m_full/SBER.parquet, … fwd/sber_m10/SBER_m10_fwd.parquet]`; `files read: bars SBER only`, rc=0. Оговорка: архив `SBER.parquet` загружается `Src._read` целиком и сразу режется по begin ≤ cut (как в G1/N34); у нового файла читается только столбец begin.

## P6 — числа разделов 2–3 `RR_AUDIT.md` (и спецификации) воспроизводятся из `pre.json`
CHECK: python3 $S/chk_nums.py
EXPECT: «nums ok N/N», «missing []», код 0
EVIDENCE: `missing []`, `nums ok 81/81`, rc=0 (первый прогон, между 12:43 и 12:48 — 75/81: шесть отрицательных чисел, в тексте типографский минус; исправлен формат в `chk_nums.py`, текст не менялся)

## P7 — (при П1 истинно) спецификация полна: формула цели и правила баров; S-RRK, S-RRKl (медленная PIT-часть s_d), S-RRKp, S-RRD и вложения; свойство «константа месяца ≡ S-RCK»; главный контраст S-RRK против S-RRKl; критерии; Холм с N своей регистрации; RR-DEC; синтетика и мутации поручения п. 7; листы; время
CHECK: python3 $S/chk_spec.py
EXPECT: «spec ok N/N», «missing []», код 0
EVIDENCE: `leaves in spec 6/6`, `missing []`, `spec ok 46/46`, rc=0

## P8 — (при П1 истинно) `GATES_RR.md`: лист на каждый лист спецификации, у каждого гейта CHECK/EXPECT/EVIDENCE
CHECK: python3 $S/chk_gates_rr.py
EXPECT: «leaves ok N/N», код 0
EVIDENCE: `gates 18; without CHECK/EXPECT/EVIDENCE: []`, `registry count 18 = gates 18: True`, `leaves ok 6/6` (кодер + тестировщик на каждый из 6 листов), rc=0 (первый прогон — реестр «0 из 16» при 17 гейтах и без тестировщика RR-RUN: добавлен лист RR-RUN-T, реестр исправлен на 18)

## P9 — (при П1 истинно) оценка времени опирается на замеры: S-RCK 7 с (`S_R_REPORT.md:255`) и время S-RCD из его отчёта/логов
CHECK: python3 $S/chk_spec.py --time
EXPECT: «time sources ok», код 0
EVIDENCE: `S_R_REPORT.md:255 = '| S-RCK | 3750 | 7 |' -> True`, `RD/_part/rcd: files 106, mtime span 6.3 s -> True`, `time sources ok`, rc=0

## P10 — (при П1 истинно) обёртка цели совместима с проходом без правки модулей `S.AC.FREEZE`: подмена rv в Ctx и Data при y* ≡ y даёт ту же потерю R побитно на синтетике (известный ответ для листа RR-CORE)
CHECK: python3 $S/chk_wrap.py
EXPECT: «wrap identity ok», «training sees rv*, validation sees rv: ok», код 0
EVIDENCE: (запуск `python3 -W ignore $S/chk_wrap.py`) `base: λ* 0.1, w (2, 2, 2)`; `rv*=2rv: λ* 0.1, max|Δθ| 1.08e-17, max|ΔG| 5.55e-17, c ratio 2.000000, m ratio 2.000000`; `rv*=rv·шум: max|Δθ| к базе 3.556e-02; x0 = rv*/F0: True; ctx.rv = RV: True; |ΔG| правильная vs мутация 3.692e-04`; `wrap identity ok`; `training sees rv*, validation sees rv: ok`, rc=0

## P11 — только чтение (повтор G11 в конце продолжения)
CHECK: python3 $S/snap.py --out $S/sha_after2.json --cmp $S/sha_before.json
EXPECT: «DIFF none», код 0
EVIDENCE: 12:48:07: `DIFF none`, rc=0

## Реестр продолжения
закрыто 12 из 12 (P0–P11). Гейты до стопа G0–G11 — история (выше); их ABANDON закрыт продолжением: G0 → P1, G3 → P2, G4 → P3, G5 → P4, G7 → P6, G8 → P7, G9 → P8, G10 → P9; G1 переоценён решением дирижёра (P0).
