# GATES — Ц18г, пакет лучшего варианта с полем `portfel` (круг 13), kodir, 07.12.2026

Задание: `docs/plany/diap/zadaniya/C18_kod.md`; контракт — `C_KONTRAKT_DOP6.md` (разделы 6, 7). Владение: `scripts/diap/luchshij_c_portfel.py` (нов.),
`luchshij_c_ustoj.py`, `luchshij_c_tekst.py`, `luchshij_c.py`, `tests/diap/test_c_c13_paket.py`, этот файл. Каждая команда — из корня копии.

## G1 — тесты пакета: соседи 1304, разное число сдвигов, совпавшие и недопустимые участники, префикс и подпись, фразы, OtkazTeksta, без портфеля — прежнее
CHECK: python3 -m pytest tests/diap/test_c_c13_paket.py -q
EXPECT: все passed, 0 failed
EVIDENCE: `13 passed in 1.36s`

## G2 — прежние тесты `test_c_` зелёные (включая тест ширины 60 знаков и тесты листов б, в)
CHECK: python3 -m pytest tests/diap -q -k test_c_
EXPECT: 0 failed
EVIDENCE: `1486 passed, 1088 deselected in 113.09s`

## G3 — мутации пойманы: сдвинута только база; сдвинут один участник; фраза без доли; приставка потеряна
CHECK: копия `scripts/diap` в scratchpad `c18g_<имя>/`, правка, `C_DIAP_SKRIPTY=<копия> python3 -m pytest tests/diap/test_c_c13_paket.py -q`
EXPECT: в каждой копии ≥ 1 failed; на оригинале 0 failed
EVIDENCE: 4 из 4 пойманы: baza (сдвинута только база) `4 failed`, odin (один участник) `4 failed`, dolya (фраза без доли) `2 failed`, pristavka (без «portfel.») `5 failed`; оригинал `13 passed`

## G4 — размеры, компиляция, самопроверка
CHECK: python3 -m py_compile scripts/diap/luchshij_c*.py; wc -l scripts/diap/luchshij_c*.py; python3 scripts/diap/luchshij_c_portfel.py
EXPECT: файлы ≤ 500 строк; самопроверка «пройдена»
EVIDENCE: `luchshij_c_portfel.py` 131, `luchshij_c_tekst.py` 457, `luchshij_c_ustoj.py` 345, `luchshij_c.py` 298; `luchshij_c_portfel: самопроверка пройдена 9`

## Стыки и отступления
- Отступление: `luchshij_c_ustoj.sosedi` передаёт в `luchshij_c_portfel.sosedi` новую функцию `sdvigi_opisaniya(op, bar)` (правила базы + `vtoroe.` + `vtoroe.ves_pervogo`, вынесена из прежнего тела без изменений), а не только `_sdvigi_pravila`: иначе у участников не было бы сдвигов второго правила.
- Круговая связь `luchshij_c_tekst` ↔ `luchshij_c_portfel` (`NAZVANIYA`, `OtkazTeksta`) разорвана ленивым импортом в `pravila_slovami`.
- Подпись «… (второе правило) (портфель): …» у `portfel.vtoroe.otkl_atr` (66 знаков) и `portfel.vtoroe.okno_vhoda[0/1]` (62–63) длиннее 60 — прежний отказ `stroka`, как велит раздел 6 ДОП6 (тест закрепляет). Решение — за дирижёром (сократить названия или оставить).
