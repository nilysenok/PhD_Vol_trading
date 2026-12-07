# GATES T6 — тест круга 18 после появления вариантов X — 07.12.2026

Правка: `tests/test_kontr_pr_krug18_karta.py` — функция `pozdnie_varianty()` (варианты из `KARTOCHKA_N.json`, N > 18) и исключение `p.stem not in pozdnie` в `test_s1_sovpadenie_s_prezhnimi_nazvano_v_kartochke`. Ни один assert не тронут.

G1. CHECK: `python3 -m pytest tests/test_kontr_pr_krug18_karta.py -q -p no:cacheprovider`
EXPECT: 28 passed
EVIDENCE: 28 passed in 1.80s (до правки: 1 failed, 27 passed — мутация «прежний список» падает: U01 совпал с X01, X02, X03, X10 и т. д.)

G2. CHECK: `git diff tests/test_kontr_pr_krug18_karta.py | grep -c '^-.*assert'`
EXPECT: 0
EVIDENCE: 0 (numstat: 8 добавлено, 1 изменена строка `prezhnie = ...`)

G3. CHECK: `python3 -m pytest tests/test_kontr_pr_krug*_karta.py -q -p no:cacheprovider`
EXPECT: зелёный
EVIDENCE: 715 passed in 9.32s

G4. CHECK: `git status --short tests/`
EXPECT: правлен один файл (`M tests/test_kontr_pr_krug18_karta.py`; `?? tests/test_kontr_pr_krug20_karta.py` — чужой, не мой)
EVIDENCE: совпало
