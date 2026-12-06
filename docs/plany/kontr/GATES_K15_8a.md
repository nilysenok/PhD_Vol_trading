# GATES K15-8a — варианты круга 8 в JSON, толкования, тест-сверка (без счёта), 06.12.2026

Задание: `zadaniya/K15_krug_8_json.md`. Владение: `pravila/varianty/H01..H28.json`, `KARTOCHKA_8.json`, `pravila/KRUG_8_opredeleniya.md`, `tests/test_kontr_pr_krug8_karta.py`, этот файл.

G1. 28 JSON загружаются загрузчиком движка и равны таблицам карточки 8 и разделу «Общие».
CHECK: `cd /Users/nilysenok/Developer/PhD_Vol_trading_gl3v_kontr && python3 -m pytest tests/test_kontr_pr_krug8_karta.py -q -k "g_ravny or zagruzka"`
EXPECT: все выбранные тесты passed
EVIDENCE: 28 passed, 34 deselected (56 = 28 сверок + 28 загрузок в сумме с прочими: см. полный прогон)

G2. `KARTOCHKA_8.json` — 28 вариантов по порядку H01…H28, `popytka_nachalo` 345, `opredelenie`, `shkala`.
CHECK: `python3 -m pytest tests/test_kontr_pr_krug8_karta.py -q -k spisok`
EXPECT: passed
EVIDENCE: 1 passed, 61 deselected

G3. Толкования Р95… записаны в `KRUG_8_opredeleniya.md`.
CHECK: `python3 -m pytest tests/test_kontr_pr_krug8_karta.py -q -k tolkovaniya`
EXPECT: passed
EVIDENCE: 1 passed, 61 deselected (Р95–Р105 подряд)

G4. Мутанты сверки пойманы.
CHECK: `python3 -m pytest tests/test_kontr_pr_krug8_karta.py -q -k myutanty`
EXPECT: passed
EVIDENCE: 1 passed, 61 deselected (32 мутации + карточка другого варианта)

G5. Только новые файлы владения; счёт не запускался.
CHECK: `git status --short` (в копии)
EXPECT: новые файлы только из списка владения
EVIDENCE: новые — GATES_K15_8a.md, KRUG_8_opredeleniya.md, H01–H28.json, KARTOCHKA_8.json, test_kontr_pr_krug8_karta.py (плюс чужой `moex_volatility/kontr/out/`, существовал до работы); в тесте только `variant.zagruzit` и `variant.hesh`

Полный прогон: `python3 -m pytest tests/test_kontr_pr_krug8_karta.py -q` — EXPECT: все passed. EVIDENCE: 62 passed in 0.44s
