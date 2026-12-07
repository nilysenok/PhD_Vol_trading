# GATES — Ц18ж, описания 16 вариантов карточки C13, kodir, 07.12.2026

Задание: `docs/plany/diap/zadaniya/C18_kod.md`; контракт — `C_KONTRAKT_DOP6.md` (раздел 5). Владение: `kartochki/C13_varianty.json`,
`tests/diap/test_c_c13_varianty.py`, этот файл. Счёт не запускался; `c.py` не вызывался.

## G1 — тесты описаний (16 вариантов, номера, хэши разные, контроли, stress, портфели, примечания)
CHECK: python3 -m pytest tests/diap/test_c_c13_varianty.py -q
EXPECT: все passed, 0 failed
EVIDENCE: `11 passed in 0.62s`

## G2 — json нормализуется, 16 разных хэшей, контроли равны № 803 C11 и № 708 C10
CHECK: python3 -m pytest tests/diap/test_c_c13_varianty.py -q -k "normalizuyutsya or kontrol_hesh"
EXPECT: 2 passed
EVIDENCE: оба теста входят в прогон G1 (11 passed); хэши 1208 и 1308 равны строкам реестра C11 № 803 и C10 № 708

## G3 — общий прогон test_c_
CHECK: python3 -m pytest tests/diap -q -k test_c_
EXPECT: 0 failed
EVIDENCE: `1450 passed, 1088 deselected in 109.53s`

## G4 — мутации записи пойманы (копия json в scratchpad `c18zh_m/x.json`, путь — `C13_VARIANTY_FAJL`)
CHECK: скрипт `scratchpad/c18zh_m/mut.py`: правка копии, прогон теста
EXPECT: в каждой копии ≥ 1 failed; оригинал 0 failed
EVIDENCE: 7 из 7 пойманы: 1202 без участника (2 failed); 1205 без участника (3); 1207 без отбора (3); 1201 вход 18:00 (2); 1208 объём 2,1 (2); 1308 без `kontrol` (1); stress S6 без SS (1). Оригинал — 11 passed.
