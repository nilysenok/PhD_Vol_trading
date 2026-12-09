# Гейты Z26 — пакет в двух периодах для цепочек Г7д (основная) и С (кандидат) — kodir
Ветка `gl3-v-gibrid`. Задание `zadaniya/Z26_paket_g7d_s.md` (09.12.2026). Гейты записаны до работы (09.12.2026); EVIDENCE — `pending` до прогона. Коммита нет. Блоков владельца напрямую нет.

## G1 — тесты пакета, включая новые
CHECK: `python3 -m pytest tests/gl3v_gibrid/test_paket*.py -q; echo rc=$?`
EXPECT: rc=0; новые тесты (`test_paket_s.py`): цепочка С пакета = ряды круга 15 (слои Лп и Рс — известные ответы на синтетике, мутации «Лп по ошибкам Г7д», «Рс на горизонте без Рс» ловятся); цепочка Г7д = ряды круга 13; сходимость М17 обеих цепочек и второго периода с таблицами кругов 13 и 15 на настоящих рядах; попарный тест С против Г7д на синтетике с известным ответом (знак, равные ряды, одна сторона лучше) и мутация «знак наоборот» ловится; сравнение числа бумаг, где С лучше.
EVIDENCE: 09.12.2026 03:0x — `76 passed in 90.13s`, rc=0 (в том числе test_paket_s.py и test_paket_sravn.py; мутации «Лп по ошибкам Г7д», «Рс на горизонте без Рс», «состав h22 без Рс», «знак наоборот» ловятся).

## G2 — пакет Г7д, `--check`
CHECK: `python3 -m models_v2.gl3v.gibrid.paket --ryady data/regen/gl3v_gibrid/krug_13 --imya G7d --ryady2026 data/regen/gl3v_gibrid/krug_13 --check; echo rc=$?`
EXPECT: rc=0, «ИТОГ: ВСЁ СОВПАЛО»; М17 0.291806 / 0.563207 / 0.736664 (full), 0.225328 / 0.340976 / 0.395381 (т2019); период по 03.02.2026 сходится с `krug_13/PERIOD_2026.csv` до 1e-9 (М17 и число строк).
EVIDENCE: фон, `z26_chk_g7d.txt`: все файлы «совпал», «сверок: 231, расхождений: 0; макс. отклонение 4.89e-10», сдвиг {G7d_h1/h5/h22: True}, «ИТОГ: ВСЁ СОВПАЛО», rc=0. Регрессия Г7п (`--check` прежнего пакета после правок общих `paket*.py`): тот же итог, rc=0.

## G3 — пакет С, `--check`
CHECK: `python3 -m models_v2.gl3v.gibrid.paket --ryady data/regen/gl3v_gibrid/krug_15 --imya S --ryady2026 data/regen/gl3v_gibrid/krug_15 --check; echo rc=$?`
EXPECT: rc=0, «ИТОГ: ВСЁ СОВПАЛО»; М17 0.287874 / 0.542825 / 0.683335 (full), 0.223816 / 0.335545 / 0.392105 (т2019); период по 03.02.2026 сходится с `krug_15/PERIOD_2026.csv` до 1e-9; в `VKLAD_KOMPONENT` слои Лп и Рс по горизонтам; в `VESA_VO_VREMENI` множитель Лп и коэффициент Рс по месяцам.
EVIDENCE: `z26_chk_s.txt`: «сверок: 231, расхождений: 0; макс. отклонение 4.89e-10», сдвиг {S_h1/h5/h22: True} (на h5 по приращениям: разрыв по уровню 0,0112 > 0,01 — записан в OTCHET_PAKET), «ИТОГ: ВСЁ СОВПАЛО», rc=0.

## G4 — таблицы обоих пакетов, сравнительная таблица, σ-ряды
CHECK: `ls docs/plany/gibrid/paket/G7d docs/plany/gibrid/paket/S data/regen/gl3v_gibrid/paket/G7d data/regen/gl3v_gibrid/paket/S docs/plany/gibrid/paket/SRAVNENIE_G7d_S.csv`; `python3 -m models_v2.gl3v.gibrid.paket_sravn --check; echo rc=$?`
EXPECT: в каждом пакете PO_GODAM, PO_BUMAGAM (с срезом y2026), VKLAD_KOMPONENT, VESA_VO_VREMENI, POPARNO, TABL_3_5…3_8, M17_PO_RYADAM, PERIOD_2026, PRILOZHENIE.md, OTCHET_PAKET.md; SIGMA_*_h{1,5,22}.parquet, UREZ_*, SDVIG_*.csv (ok на трёх горизонтах), SHA256SUMS.txt; SRAVNENIE_G7d_S.csv записана; `paket_sravn --check` rc 0.
EVIDENCE: `ls` — в обоих `docs/plany/gibrid/paket/{G7d,S}/` 13 файлов (PO_GODAM, PO_BUMAGAM, VKLAD_KOMPONENT, VESA_VO_VREMENI, POPARNO, TABL_3_5…3_8, M17_PO_RYADAM, PERIOD_2026, PRILOZHENIE.md, OTCHET_PAKET.md); в `data/regen/gl3v_gibrid/paket/{G7d,S}/` SIGMA×3, UREZ×3, SDVIG, SHA256SUMS.txt; `paket_sravn --check`: «285 строк — совпала; сверок: 39, расхождений: 0; ИТОГ: ВСЁ СОВПАЛО», rc=0. Максимум date в SIGMA — 2026-02-02, tp — 2026-02-03.

## G5 — отчёты с пометками статуса и оговорками
CHECK: `grep -c "кандидат С: отступление от правила принятия (по горизонтам), состав — отбор по full и тесту 2019; ждёт владельца" docs/plany/gibrid/paket/S/OTCHET_PAKET.md docs/plany/gibrid/paket/S/PRILOZHENIE.md`; `grep -c "89 %" docs/plany/gibrid/paket/S/OTCHET_PAKET.md`; `grep -c "0,0895" docs/plany/gibrid/paket/S/OTCHET_PAKET.md`; `grep -c "У-14" docs/plany/gibrid/paket/G7d/OTCHET_PAKET.md`; `grep -c "DOPOLNENIE.csv" docs/plany/gibrid/paket/G7d/OTCHET_PAKET.md`
EXPECT: каждый счёт ≥ 1 (пометка статуса дословно в обоих файлах цепочки С; оговорки h22 89 % и 0,0895; У-14, запас h1, состав по правилу принятия, слои выходных сессий — 2025 год, два события дополнения — в пакете Г7д).
EVIDENCE: статус дословно — OTCHET 1, PRILOZHENIE 2; «89 %» — 3; «0,0895» — 3; «У-14» (G7d OTCHET) — 2; «DOPOLNENIE.csv» (G7d OTCHET) — 2. Все ≥ 1.

## G6 — границы
CHECK: `git status --short | grep -v '^[MA] '`; `git status --short docs/plany/gibrid/paket/G6p docs/plany/gibrid/paket/G7p | wc -l`; максимум дат в читаемых данных.
EXPECT: новые/изменённые файлы только из владения (`paket*.py`, `test_paket*.py`, `paket/{G7d,S}/`, `SRAVNENIE_G7d_S.csv`, `data/regen/gl3v_gibrid/paket/{G7d,S}/`, этот файл); `paket/G6p` и `paket/G7p` не менялись (0 строк); общий код и код кругов не менялись; данных позже 27.02.2026 нет, строки 2026 — только 05.01–03.02.2026.
EVIDENCE: `git status` не-проиндексированное: M `paket.py`, `paket_prilozhenie.py`, `paket_vklad.py`; новые `GATES_Z26.md`, `paket/{G7d,S}/`, `SRAVNENIE_G7d_S.csv`, `paket_g7d.py`, `paket_ogovorki.py`, `paket_s.py`, `paket_sravn.py`, `test_paket_s.py`, `test_paket_sravn.py` — всё во владении; `paket/G6p`, `paket/G7p` — 0 строк; код кругов и общий код не менялись; данные — до 03.02.2026 (цель), после 27.02.2026 не читались.

## Реестр
закрыто 6 из 6; ABANDON: 0; pending: 0
