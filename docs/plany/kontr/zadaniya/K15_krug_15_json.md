# Задание K15-15a — варианты круга 15 в JSON, толкования, тест-сверка (БЕЗ счёта) — 06.12.2026 23:35

Форма, запреты, гейты и отчёт — **как в `docs/plany/kontr/zadaniya/K15_krug_14_json.md`** (прочитать целиком вместе с формами, на которые оно ссылается), с заменами:
- Карточка: `docs/plany/kontr/pravila/KARTOCHKA_15.md` (записана до счёта — не менять). Блок `razryv_div` — `DVIZHOK.md`, «Дополнение K27» (пример JSON там же).
- Владение (только новые файлы): `docs/plany/kontr/pravila/varianty/Q01.json` … `Q14.json`, `varianty/KARTOCHKA_15.json`, `docs/plany/kontr/pravila/KRUG_15_opredeleniya.md`, `tests/test_kontr_pr_krug15_karta.py`, `docs/plany/kontr/GATES_K15_15a.md`.
- `KARTOCHKA_15.json`: `{"karta": 15, "varianty": ["Q01", …, "Q14"], "popytka_nachalo": 625, "opredelenie": "s_dividendami", "shkala": "kalendarnaya"}`.
- Толкования — с Р171. Обязательно записать: S1 — `razryv_div.vyhod = uroven` с `cel`; S2 — `razryv_div.vyhod = srednyaya` с `okno`; `min_dolya`, `sdvig`, `min_razryv` — одинаковые у S1 и S2; «время» — `vyhod.max_bar` в днях у S1 и S2; `tf_signala = tf_vhoda = 1d`, `den = osnovnaya`, длинные, `vyhod.srednyaya.tip = net`; Q12 — у S1 `cel` 0,5 (поле `okno` — умолчание), у S2 `okno` 10 (поле `cel` — умолчание); Q13 — блок `rynok` как у `varianty/I06.json`; Q14 — `trend`: `po_trendu`, `1d`, 200; семейства — из таблицы карточки.
- Образцы круга 14: `KRUG_14_opredeleniya.md`, `tests/test_kontr_pr_krug14_karta.py`.
- Тест: как в круге 14 (сверка с таблицей карточки, мутанты, «блоки `S1` и `S2` не равны ни одному прежнему варианту кругов 1–14», загрузка каждого варианта движком без ошибки).
- **Счёт не запускать. Код движка (`moex_volatility/`) не править.**
- Гейты — `GATES_K15_15a.md`: G1 14 JSON = карточка (тест); G2 список, 625, два ключа; G3 толкования; G4 мутанты; G5 нет повторов прежних правил; G6 только новые файлы, счёт не запускался, `git status --short moex_volatility/kontr/pravila` пуст.
