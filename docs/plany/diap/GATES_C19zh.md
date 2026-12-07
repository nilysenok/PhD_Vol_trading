# GATES — Ц19ж, описания 12 вариантов карточки C14, kodir, 07.12.2026

Задание: `docs/plany/diap/zadaniya/C19zh_varianty.md`; сетки — `krugi/c14_setka_S5.md`, `krugi/c14_setka_S6.md` (разделы точных описаний); карточка — `kartochki/C14.md`.
Владение: `kartochki/C14_varianty.json`, `tests/diap/test_c_c14_varianty.py`, этот файл. Счёт не запускался; `c.py` не вызывался; код `scripts/` не менялся.

## G1 — тесты описаний (12 вариантов, номера, хэши, контроли, stress, портфели ≤ 20)
CHECK: python3 -m pytest tests/diap/test_c_c14_varianty.py -q
EXPECT: все passed, 0 failed
EVIDENCE: `10 passed in 0.92s`

## G2 — хэши 12 описаний равны заявленным в сетках; 12 разных; контроли = C13 № 1202 (реестр № 1017) и № 1305 (реестр № 1027); остальные 10 в реестре отсутствуют
CHECK: python3 -m pytest tests/diap/test_c_c14_varianty.py -q -k "normalizuyutsya or hesh_ravny or kontrol_hesh or ostalnye"
EXPECT: 4 passed
EVIDENCE: `4 passed, 6 deselected`; 12 хэшей равны заявленным в сетках, 12 разных; 1406 = C13 № 1202 (реестр № 1017), 1506 = C13 № 1305 (реестр № 1027)

## G3 — общий прогон test_c_
CHECK: python3 -m pytest tests/diap -q -k test_c_
EXPECT: 0 failed
EVIDENCE: `1496 passed, 1088 deselected in 140.70s`
