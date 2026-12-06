# Задание K15-14a — варианты круга 14 в JSON, толкования, тест-сверка (БЕЗ счёта) — 06.12.2026 22:28

Форма, запреты, гейты и отчёт — **как в `docs/plany/kontr/zadaniya/K15_krug_13_json.md`** (прочитать целиком вместе с формами `K15_krug_12_json.md`, `K15_krug_11_json.md` и `K15_krug_8_json.md`, на которые оно ссылается), с заменами:
- Карточка: `docs/plany/kontr/pravila/KARTOCHKA_14.md` (записана до счёта — не менять). Блок `rang` — `DVIZHOK.md`, «Дополнение K25» (пример JSON там же).
- Владение (только новые файлы): `docs/plany/kontr/pravila/varianty/P01.json` … `P14.json`, `varianty/KARTOCHKA_14.json`, `docs/plany/kontr/pravila/KRUG_14_opredeleniya.md`, `tests/test_kontr_pr_krug14_karta.py`, `docs/plany/kontr/GATES_K15_14a.md`.
- `KARTOCHKA_14.json`: `{"karta": 14, "varianty": ["P01", …, "P14"], "popytka_nachalo": 597, "opredelenie": "s_dividendami", "shkala": "kalendarnaya"}`.
- Толкования — с Р159. Обязательно записать: S1 — `rang.sila = z`, `sila_okno` 60; S2 — `rang.sila = polosa`, `sila_okno` 20; «N» — `rang.n`; «недель» — `rang.okno` (у S2 в оценке не участвует, но в JSON пишется то же значение, что у S1); `porog` — `rang.porog` у S1 и S2; `tf_signala = tf_vhoda = 1d`, `den = osnovnaya`, длинные, `vyhod.srednyaya.tip = net`; «рынок N» — блок `rynok` как у `varianty/I06.json` с нужным окном; P14 — без блока `rynok`; P10 — `trend`: `po_trendu`, `1d`, 200; P09 — `vyhod.max_bar = 3`; семейства — из таблицы карточки.
- Образцы круга 13: `KRUG_13_opredeleniya.md`, `tests/test_kontr_pr_krug13_karta.py`.
- Тест: как в круге 13 (сверка с таблицей карточки, мутанты, «блоки `S1` и `S2` не равны ни одному прежнему варианту кругов 1–13», загрузка каждого варианта движком без ошибки).
- **Счёт не запускать. Код движка (`moex_volatility/`) не править** — во время твоей работы идёт независимая проверка, которой нужен неизменный `sha_koda`.
- Гейты — `GATES_K15_14a.md`: G1 14 JSON = карточка (тест); G2 список, 597, два ключа; G3 толкования; G4 мутанты; G5 нет повторов прежних правил; G6 только новые файлы, счёт не запускался, `git status --short moex_volatility/kontr/pravila` пуст.
