# GATES K15-7a — варианты круга 7 в JSON, толкования, тест-сверка (без счёта), 06.12.2026

Задание: `zadaniya/K15_krug_7_json.md`. Владение: `pravila/varianty/G01..G20.json`, `KARTOCHKA_7.json`, `pravila/KRUG_7_opredeleniya.md`, `tests/test_kontr_pr_krug7_karta.py`, этот файл.

G1. 20 JSON загружаются загрузчиком движка и равны таблицам карточки 7 и разделу «Общие».
CHECK: `cd /Users/nilysenok/Developer/PhD_Vol_trading_gl3v_kontr && python3 -m pytest tests/test_kontr_pr_krug7_karta.py -q -k "g_ravny or zagruzka"`
EXPECT: все выбранные тесты passed
EVIDENCE: 44 passed, 6 deselected

G2. `KARTOCHKA_7.json` — 24 варианта по порядку (E02, E03, E06, E11, G01…G20), `popytka_nachalo` 297, `opredelenie` и `shkala`.
CHECK: `python3 -m pytest tests/test_kontr_pr_krug7_karta.py -q -k spisok`
EXPECT: passed
EVIDENCE: 1 passed, 49 deselected

G3. Толкования Р84… записаны в `KRUG_7_opredeleniya.md` (обе стороны, отбор N при пороге < 2,0, max_bar на 4h/1h, тренд и индекс внутридневных при den = osnovnaya, net у G19, фильтр рынка у G20, семейства).
CHECK: `python3 -m pytest tests/test_kontr_pr_krug7_karta.py -q -k tolkovaniya`
EXPECT: passed (номера Р84… подряд, все темы названы)
EVIDENCE: 1 passed, 49 deselected (Р84–Р94 подряд)

G4. Мутанты сверки пойманы.
CHECK: `python3 -m pytest tests/test_kontr_pr_krug7_karta.py -q -k myutanty`
EXPECT: passed
EVIDENCE: 1 passed, 49 deselected (26 мутаций + карточка другого варианта)

G5. Только новые файлы владения; счёт не запускался.
CHECK: `git status --short` (в копии)
EXPECT: новые файлы только из списка владения (прочие строки — чужие листы); `krug --karta 7` и показатели G не запускались (в тесте нет вызовов движка кроме `variant.zagruzit` и `variant.hesh`)
EVIDENCE: новые — GATES_K15_7a.md, KRUG_7_opredeleniya.md, G01–G20.json, KARTOCHKA_7.json, test_kontr_pr_krug7_karta.py; счёт не запускался

Полный прогон: `python3 -m pytest tests/test_kontr_pr_krug7_karta.py -q` — EXPECT: все passed. EVIDENCE: 50 passed in 0.20s
