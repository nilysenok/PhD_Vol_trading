# GATES — Ц18б, поле `portfel` и сумма (круг 13), kodir, 07.12.2026

Задание: `docs/plany/diap/zadaniya/C18_kod.md`; контракт — `C_KONTRAKT_DOP6.md` (разделы 1, 2, 7). Владение: `scripts/diap/c_portfel.py` (нов.),
`scripts/diap/c_variant.py`, `tests/diap/test_c_c13_polya.py`, `tests/diap/test_c_c13_summa.py`, этот файл.
Каждая команда — из корня копии. Гейты записаны до тестов; EVIDENCE — вывод итогового прогона.

## G1 — тесты поля: хэши реестра прежние, канон, отказы раздела 1, 16 описаний, участники 1202
CHECK: python3 -m pytest tests/diap/test_c_c13_polya.py -q
EXPECT: все passed, 0 failed
EVIDENCE: `52 passed in 0.80s`

## G2 — тесты суммы (`slozhit`, `schitat` с подставным `odin`)
CHECK: python3 -m pytest tests/diap/test_c_c13_summa.py -q
EXPECT: все passed, 0 failed
EVIDENCE: `16 passed in 0.67s`

## G3 — прежние тесты `test_c_` зелёные (без новых падений)
CHECK: python3 -m pytest tests/diap -q -k test_c_
EXPECT: 0 failed
EVIDENCE: `1439 passed, 1088 deselected in 107.69s` (в прогон вошёл и тест листа Ц18в на момент запуска; 0 failed)

## G4 — мутации пойманы: null в каноне; portfel принят в замене; принят во vtoroe; одинаковые участники; вес не применён; журнал — серия; razmer дважды
CHECK: по каждой мутации копия `scripts/diap` в scratchpad `c18b_<имя>/`, правка, `C_DIAP_SKRIPTY=<копия> python3 -m pytest tests/diap/test_c_c13_polya.py tests/diap/test_c_c13_summa.py -q`
EXPECT: в каждой копии ≥ 1 failed; на оригинале 0 failed
EVIDENCE: 9 из 9 пойманы (в каждой копии `1 failed`): null_v_kanone, portfel_v_zamene, portfel_vo_vtoroe, odinakovye, ves_ne_primenen, zhurnal_seriya, razmer_dvazhdy, rezultat_bez_razmera, bez_vzaimozacheta (последние две — сверх списка); оригинал 0 failed; прогон — скрипт в scratchpad `mut_c18b.py`, копии `c18b_*`

## G5 — размеры и самопроверка
CHECK: wc -l scripts/diap/c_portfel.py scripts/diap/c_variant.py; python3 scripts/diap/c_portfel.py; python3 scripts/diap/c_variant.py
EXPECT: файлы ≤ 500 строк; обе самопроверки печатают «пройдена»
EVIDENCE: `132` и `394` строки; `c_portfel: самопроверка пройдена`, `c_variant: самопроверка пройдена`
