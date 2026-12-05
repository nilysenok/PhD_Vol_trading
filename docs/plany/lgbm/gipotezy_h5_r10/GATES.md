# GATES — В19-SV5: свежий взгляд на h5 (тест 2019), analitik, 05.12.2026 (записан до работы, 14:53 MSK по `date`; EVIDENCE — 15:08–15:20)

Все команды — из корня `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm`. Обучений бустинга и pytest не запускаю. Пишу только в `docs/plany/lgbm/gipotezy_h5_r10/`.

## G1 — карта испробованного покрывает все девять каталогов кругов h5 (gipotezy_h5, _r2 … _r9) и пункты (а)–(и) задания
CHECK: for d in gipotezy_h5 gipotezy_h5_r2 gipotezy_h5_r3 gipotezy_h5_r4 gipotezy_h5_r5 gipotezy_h5_r6 gipotezy_h5_r7 gipotezy_h5_r8 gipotezy_h5_r9; do grep -c "$d/" docs/plany/lgbm/gipotezy_h5_r10/OTCHET_V19_SV5.md; done
EXPECT: девять чисел, каждое ≥ 1
EVIDENCE: «1 1 1 1 1 1 1 1 1», rc 0 (15:19). Пункты (а)–(и) — разд. 2 отчёта, списком.

## G2 — ≥ 5 карточек H5-60… с полями как H22-16.md
CHECK: ls docs/plany/lgbm/gipotezy_h5_r10/H5-6*.md | wc -l
EXPECT: ≥ 5
EVIDENCE: «6» (H5-60 … H5-65), rc 0 (15:19). sha256 до первого счёта — `REGISTR.md` (15:00:58; первый счёт 15:03:12, `diag/RUN.csv`).

## G3 — диагностика одной командой; отказ в коде при t⁺ > 2021-12-31; первая строка воспроизводит 0,369363 и 0,361472
CHECK: python3 -W ignore docs/plany/lgbm/gipotezy_h5_r10/diag/sv5.py
EXPECT: rc 0; первая строка «М17 dev GF175 0.369363 · H5-7.SREZ 0.361472»; строка «guard: OK»
EVIDENCE: rc 0 (15:08:43); первая строка «М17 dev GF175 0.369363 · H5-7.SREZ 0.361472 (ref 0.369363 / 0.361472; |Δ| 0.0e+00 / 4.6e-07)»; «guard: OK (строка с t⁺ 2022-01-03 — отказ)»; «gamma-GLM известный ответ: max |Δb| 0.0022»; чтения h5lib 7 файлов, запрещённых 0.

## G4 — чисел full нет в файлах листа
CHECK: grep -rniE "full|_add_" docs/plany/lgbm/gipotezy_h5_r10/ | grep -viE "не (читал|считал|читались|открывал)|запрещ|риск для full|на full|h5 full|full не|GATES.md" | wc -l
EXPECT: 0 (каждое упоминание full — только как «риск для full» / запрет, без чисел)
EVIDENCE: до написания отчёта (15:12) — 10 строк: `np.full` ×2 (sv5lib.py), список запрещённых путей (sv5.py), заголовок «## Пометка о full» ×6 карточек, «Для ворот full нужен full-ряд H1-5.OBA» (H5-61). Чисел full среди них нет, но вывод ≠ EXPECT.

## G4b — (добавлен 15:19 вместо G4; G4 не удалён) рядом со словом full нет чисел ни в одном файле листа
CHECK: grep -rnoiE "full[^|]{0,30}[0-9]+[,.][0-9]{2,}|[0-9]+[,.][0-9]{2,}[^|]{0,30}full" docs/plany/lgbm/gipotezy_h5_r10/ | grep -v "np.full" | wc -l
EXPECT: 0
EVIDENCE: «0», rc 0 (15:19). Строк со словом full всего 27 (кроме `np.full`) — заголовки карточек, «риск для full», запреты; ни одна не содержит числа full.

## ABANDON (только с причиной; гейт не удалять и не переписывать)
ABANDON: G4 CHECK написан с ошибкой: ловит `np.full` и обязательный заголовок шаблона карточки «Пометка о full», поэтому EXPECT 0 недостижим при соблюдении шаблона H22-16; проверка заменена G4b.

## Реестр
закрыто 4 из 5 (G1, G2, G3, G4b); ABANDON: 1 (G4); pending: 0
