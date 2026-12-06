# GATES K15-11a — варианты круга 11 в JSON (без счёта), 06.12.2026

Правила: `/Users/nilysenok/Developer/PhD_Vol_trading/.claude/rules/polnota.md`. Задание: `zadaniya/K15_krug_11_json.md` (форма — `K15_krug_8_json.md`).

## G1 — 20 JSON равны карточке
CHECK: `python3 -m pytest tests/test_kontr_pr_krug11_karta.py -q -k "ravny or zagruzka or tablica or osobye"`
EXPECT: все passed, код 0
EVIDENCE: 42 passed, 5 deselected

## G2 — список, 501, два ключа
CHECK: `python3 -m pytest tests/test_kontr_pr_krug11_karta.py -q -k spisok`
EXPECT: passed
EVIDENCE: 1 passed

## G3 — толкования Р128… записаны
CHECK: `python3 -m pytest tests/test_kontr_pr_krug11_karta.py -q -k tolkovaniya`
EXPECT: passed
EVIDENCE: 1 passed

## G4 — мутанты сверки пойманы
CHECK: `python3 -m pytest tests/test_kontr_pr_krug11_karta.py -q -k myutanty`
EXPECT: passed
EVIDENCE: 1 passed (32 мутанта)

## G5 — нет повторов прежних правил (хэши и блоки S1/S2 без id)
CHECK: `python3 -m pytest tests/test_kontr_pr_krug11_karta.py -q -k "heshi or povtor"`
EXPECT: passed
EVIDENCE: 2 passed

## G6 — только новые файлы, счёт не запускался
CHECK: `git status --short` (кроме `?? moex_volatility/kontr/out/`, не моё)
EXPECT: только новые файлы владения
EVIDENCE: новые: GATES_K15_11a.md, KRUG_11_opredeleniya.md, varianty/L01–L20.json, KARTOCHKA_11.json, tests/test_kontr_pr_krug11_karta.py; счёт и `krug` не запускались
