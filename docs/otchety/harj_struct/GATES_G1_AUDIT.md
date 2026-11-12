# GATES — G1-AUDIT (Ж-267): Г1 — внутрибарные диапазоны high–low 16 акций и IMOEX; отличие по коду, правило и условие запуска, далее (при «истинно») спецификация пилота; arhitektor, 13.11.2026

Задание: `docs/zadaniya/2026-11-13_g1_arhitektor.md`; блок владельца: `docs/zadaniya/2026-11-13_harj_g1_blok.md` (Ж-267).
Только чтение репозитория. Расчёты — скриптами-файлами в scratchpad, только бары до 2017-12-29, без цели t⁺ в окне D_M и без прогнозов гибрида; реестр и CHECKPOINT не трогаются.
Владение: `G1_AUDIT.md`, этот файл; при «условие истинно» — `S_G1_SPEC.md`, `GATES_G1.md`, `models_v2/s18/g1_spec_chk.py`. Файлы `R_OPTIMALITY.md`, `S_IV_SPEC.md` (другой архитектор) не трогаются.
Обозначения: `R=/Users/nilysenok/Desktop/Старое/PhD_Vol_trading`, `H=$R/docs/otchety/harj_struct`, `S=/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad/g1`.
Гейты записаны в 01:56:44 по `date`, до работы. Снимок до работы (01:56:32): `$S/git_before.txt`, `$S/sha_before.txt` (CHECKPOINT.json, ALL_TRIALS.csv). Префикс G1 свободен на 01:56:32: нет `S_G1_*`, `G1_*`, `models_v2/s18/g1_*.py`, `tests/test_s18_g1_*.py`, `data/regen/harj_struct/G1/`, ключей `S.G1.*` (класс № 182 а).
Порядок: раздел 1 (код, состав, VTBR) → раздел 2 (правило) в `G1_AUDIT.md` со временем по `date` → снимок `$S/snap.py` (sha256, время — EVIDENCE G0) → только потом скрипт расчёта `$S/g1_desc.py` → `$S/desc.json`.
EVIDENCE G0 записан в 02:04, сразу после снимка, до расчёта. EVIDENCE G1–G13 — прогон всех CHECK в 02:12:23–02:12:41 по `date`, после последней правки `G1_AUDIT.md`. Файл переписан целиком только ради EVIDENCE и реестра; гейты, CHECK и EXPECT не менялись.

## G0 — снимок правила снят до расчёта
CHECK: python3 $S/snap.py --show
EXPECT: sha256 и время снимка; `desc.json` и `g1_desc.py` в момент снимка не было
EVIDENCE: правило записано с временем 02:02:36 (из `date` перед записью); `python3 $S/snap.py` — `snapshot written 2026-11-13 02:04:24.341297; sha256 1860794b1126500a1786f30026fe18f34f10c0a93c9b011bb67a74ff4ca031e5; bytes 8956; desc.json existed at snapshot: False; g1_desc.py existed at snapshot: False`, rc=0. Записано сразу после снимка, до расчёта. `--show` в 02:12: `snapshot sha256 1860794b…31e5 mtime 2026-11-13 02:04:24.341227`, rc=0.

## G1 — проверка по коду: для каждого ряда K2, K3, X1 (e_d), cfg8 / энкодер V7, S-RCK / структурный C, W-поправки (W4, W5-G), F4 SBER есть строка таблицы раздела 1 с доказательством путь:строка; итог п. 1 записан
CHECK: python3 $S/chk_code_rows.py
EXPECT: «code rows ok N/N», код 0
EVIDENCE: `rows 12 missing [] no cite [] itog True`, `code rows ok 10/10` (K1, F4 SBER, рыночный блок, K2, K3, cfg8/энкодер, X1, S-RCK/C, W4, W5-G), rc=0

## G2 — цитаты раздела 1 «путь:строка — подстрока» воспроизводятся; сплошной поиск `high`/`low` по `models_v2/` перечислен в отчёте (каждый модуль, читающий high/low баров, упомянут с указанием, чьи бары)
CHECK: python3 $S/chk_code_cites.py
EXPECT: «code cites ok N/N», «unexpected []», код 0
EVIDENCE: `cites bad []`, `grep modules 22 unexpected (not listed in section 1) []`, `code cites ok 33/33`, `unexpected []`, rc=0. До прогона при перечитывании исправлен счёт модулей в тексте (было «13 и 9», верно «12 и 10» из 22).

## G3 — проверка VTBR (единицы цены, деления/консолидации) и состава выполнена скриптом до правила; числа раздела 1.3 есть в его выводе
CHECK: python3 $S/chk_comp_nums.py
EXPECT: «comp nums ok N/N», код 0
EVIDENCE: `missing []`; `comp.json` 01:59:46, `comp_slot.json` 02:00:27 — раньше снимка 02:04:24; `comp nums ok 32/32`, rc=0. До прогона при перечитывании исправлена фраза о доле плоских баров «ликвидных бумаг» (было «до 0,5 %», у AFLT 2015 — 1,96 %).

## G4 — порядок «правило → снимок → расчёт»: sha раздела 2 итогового файла = sha снимка = sha журнала снимка; время правила < время снимка < mtime `g1_desc.py` < mtime `desc.json`
CHECK: python3 $S/chk_order.py
EXPECT: «order ok», код 0
EVIDENCE: sha раздела = снимка = журнала = `1860794b…31e5`; `rule 02:02:36 | snapshot log 02:04:24.341297 | snapshot mtime 02:04:24.341227 | g1_desc.py mtime 02:05:45.966193 | desc.json mtime 02:06:06.094726`; `order ok`, rc=0

## G5 — расчёт воспроизводим
CHECK: python3 $S/g1_desc.py --out $S/desc2.json && cmp $S/desc.json $S/desc2.json && echo same
EXPECT: «same», код 0
EVIDENCE: `same`, rc=0 (прогон 02:07 с `-W ignore`: предупреждения numpy `… in matmul` — ложные флаги BLAS; `$S/chk_matmul.py`: расчёт с `np.einsum` даёт побайтно тот же `desc.json`, `matmul ok`, rc=0; `G1_AUDIT.md` Д-5)

## G6 — расчёт читает только бары SBER, 16 акций и IMOEX через `Src().bars(…, 2017-12-29)`; без прогнозов, реестра, CHECKPOINT, опционов, RVI; пишет только `--out`
CHECK: python3 $S/chk_inputs.py
EXPECT: «inputs ok», код 0
EVIDENCE: `g1_desc.py paths set() forbidden [] writes ['write_text', 'write_text'] bars calls ['"SBER", CUT', 't, CUT', '"IMOEX", CUT']`; `comp.py`, `comp_slot.py` — то же, по одной записи `--out`; `inputs ok`, rc=0. Первый прогон упал на ошибке самой проверки: требовался `assert` «≤ CUT 18:40» на каждый вызов `bars`, а в `comp.py` он один на цикл, в `comp_slot.py` — нет. Обрезку делает сам `Src.bars` (`limit_of(cut)`), поэтому требование снято, число `assert` печатается. Скрипты расчёта не менялись.

## G7 — проверка сдвига новых рядов (Д1) выполнена и записана первой строкой раздела 3
CHECK: python3 $S/chk_desc_nums.py --shift-only
EXPECT: «shift line ok», код 0
EVIDENCE: `missing []`, `shift line ok`, rc=0 (park16 и park^IX — максимум при s = 0; |corr| G16 — плоский профиль, максимум 0,053 < 0,1; GIX — максимум при s = 0)

## G8 — каждое число раздела 3 есть в desc.json; вердикт выведен из desc.json по правилу (флаги правила пересчитаны проверкой из чисел)
CHECK: python3 $S/chk_desc_nums.py
EXPECT: «desc nums ok N/N», код 0
EVIDENCE: `missing []`, `numbers not from desc.json: []`, `desc nums ok 36/36`, rc=0; пересчитанные флаги (T-b, C1, C2, T) = (False, False, True, False) = `rule` в desc.json

## G9 — стабильность базы — отдельная диагностика: числа печатаются в разделе 3, решение по ним не принимается; «ограничение проверки» и «вывод о признаке» записаны раздельно
CHECK: python3 $S/chk_stab.py
EXPECT: «stab ok», код 0
EVIDENCE: `missing [] separate in s3 True in s4 True flag False`, `stab ok`, rc=0

## G10 — ссылки «файл:строка» существуют
CHECK: python3 $S/chk_refs.py $H/G1_AUDIT.md
EXPECT: «refs missing []», код 0
EVIDENCE: `G1_AUDIT.md refs checked 60`; без номера строки упомянуты не созданные / чужие `R_OPTIMALITY.md`, `S_G1_SPEC.md`, `S_IV_SPEC.md`; `refs missing []`, rc=0

## G11 — ровно один вердикт; выход согласован с вердиктом (спецификация `S_G1_SPEC.md`, `GATES_G1.md`, `g1_spec_chk.py` ⇔ «условие истинно»); при «истинно» — `python3 $R/models_v2/s18/g1_spec_chk.py` проходит
CHECK: python3 $S/chk_part3.py
EXPECT: «part3 consistent», код 0
EVIDENCE: `verdict ['условие ложно'] rule.T False spec files [False, False, False] prefix files [] S.G1 keys in CHECKPOINT False`, `part3 consistent`, rc=0. Часть 3 задания (спецификация пилота) по правилу не выполняется — условие ложно.

## G12 — OHLCV-прокси: «спред», «стакан», «поток заявок» только в отрицании; опционы, RVI, implied volatility — только в запрете
CHECK: python3 $S/chk_terms.py
EXPECT: «terms ok», код 0
EVIDENCE: `spread-like hits [6, 58] bad [] | options/RVI hits [19] bad [] | OHLCV-прокси 2`, `terms ok`, rc=0. Первый прогон: строка 19 называла «режим RVI» (строковая метка в старом модуле метрик) без слова об исключении — в текст добавлено «RVI в Г1 исключён»; проверка не менялась.

## G13 — изменены только файлы владения; CHECKPOINT и реестр не изменены; N36_AUDIT.md, R_OPTIMALITY.md, S_IV_SPEC.md не тронуты
CHECK: cd $R && find . -newer $S/git_before.txt -type f -not -path './.git/*' | sort; shasum -a 256 -c $S/sha_before.txt
EXPECT: только файлы владения и служебные `./.claude/audit/…` (и файлы другого архитектора, если он их пишет); shasum — оба OK
EVIDENCE: `./.claude/audit/audit.jsonl`, `./.claude/audit/sessii/55c27e01-…__glavnaya.json` (служебные), `G1_AUDIT.md`, `GATES_G1_AUDIT.md` (мои), `GATES_IV_SPEC.md` (другой архитектор, не мой); `N36_AUDIT.md`, `R_OPTIMALITY.md`, `S_IV_SPEC.md` в списке нет; `CHECKPOINT.json: OK`, `ALL_TRIALS.csv: OK`, rc=0

## ABANDON (только с причиной; гейт не удалять и не переписывать)
нет

## Реестр
закрыто 14 из 14 (G0–G13); ABANDON: 0; pending: 0. Оговорки: у G6 и G12 первые прогоны падали. Исправлены ошибка самой проверки (G6) и одна фраза отчёта (G12); у G2 и G3 до прогона исправлены неточности текста раздела 1. Каждое исправление записано в EVIDENCE. Пороги, правило и EXPECT не менялись.
