# Задание K15-18a — варианты круга 18 в JSON, толкования, тест-сверка (БЕЗ счёта) — 07.12.2026 00:25

Форма, запреты, гейты и отчёт — **как в `docs/plany/kontr/zadaniya/K15_krug_16_17_json.md`, раздел «Круг 17»** (прочитать целиком вместе с формами, на которые оно ссылается), с заменами:
- Карточка: `docs/plany/kontr/pravila/KARTOCHKA_18.md` (записана до счёта — не менять). Блок `razryv_otkr` — `DVIZHOK.md`, «Дополнение K28». Образцы — `varianty/T03.json`, `T07.json`, `T08.json`, `KRUG_17_opredeleniya.md`, `tests/test_kontr_pr_krug17_karta.py`.
- Владение (только новые файлы): `docs/plany/kontr/pravila/varianty/U01.json` … `U10.json`, `varianty/KARTOCHKA_18.json`, `docs/plany/kontr/pravila/KRUG_18_opredeleniya.md`, `tests/test_kontr_pr_krug18_karta.py`, `docs/plany/kontr/GATES_K15_18a.md`.
- `KARTOCHKA_18.json`: `{"karta": 18, "varianty": ["U01", …, "U10"], "popytka_nachalo": 701, "opredelenie": "s_dividendami", "shkala": "kalendarnaya"}`.
- Толкования — с Р207. Обязательно: S1 — `razryv_otkr.sila = z`, `okno` 20, порог из столбца «порог S1»; S2 — `sila = polosa`, `okno` из столбца «S2: окно», порог из столбца «S2: порог»; выход одинаков у S1 и S2 (`vyhod_vremya`, `cel`); «первый час» — `vyhod_vremya = "10:40"`; «12:00» — `"11:50"`.
- Тест: как в круге 17. Проверка повторов — для **варианта целиком** (пара блоков S1 и S2 вместе не равна ни одному прежнему варианту); совпадение одного только блока S1 с прежним вариантом (U01, U02, U03, U05 повторяют S1 у T03 — названо в карточке) повтором не считается, но перечисли такие совпадения в отчёте.
- **Счёт не запускать. Код движка (`moex_volatility/`) не править** — идёт независимая проверка.
- Гейты — `GATES_K15_18a.md`: G1 10 JSON = карточка (тест); G2 список, 701, два ключа; G3 толкования; G4 мутанты; G5 нет повторов прежних вариантов целиком; G6 только новые файлы, счёт не запускался, `git status --short moex_volatility/kontr/pravila` пуст.
