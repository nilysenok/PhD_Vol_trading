# Задание K15-13a — варианты круга 13 в JSON, толкования, тест-сверка (БЕЗ счёта) — 06.12.2026 22:03

Форма, запреты, гейты и отчёт — **как в `docs/plany/kontr/zadaniya/K15_krug_12_json.md`** (прочитать целиком вместе с формами `K15_krug_11_json.md` и `K15_krug_8_json.md`, на которые оно ссылается), с заменами:
- Карточка: `docs/plany/kontr/pravila/KARTOCHKA_13.md` (записана до счёта — не менять). Поле `tf_signala = 1w` — `DVIZHOK.md`, «Дополнение K24».
- Владение (только новые файлы): `docs/plany/kontr/pravila/varianty/N01.json` … `N16.json`, `varianty/KARTOCHKA_13.json`, `docs/plany/kontr/pravila/KRUG_13_opredeleniya.md`, `tests/test_kontr_pr_krug13_karta.py`, `docs/plany/kontr/GATES_K15_13a.md`.
- `KARTOCHKA_13.json`: `{"karta": 13, "varianty": ["N01", …, "N16"], "popytka_nachalo": 565, "opredelenie": "s_dividendami", "shkala": "kalendarnaya"}`.
- Толкования — с Р146. Обязательно записать: `tf_signala = 1w`, `tf_vhoda = 1d`, база `cena` (ключ `vhod.baza` не задаётся или `cena`); «время» — `vyhod.max_bar` в днях; «рынок 200» — как у `varianty/I06.json`; «тренд 200» — `trend`: `po_trendu`, `1d`, 200, как у `varianty/I06.json`; «тренд — нет» — как у `varianty/J09.json`; «выход только по времени» — `vyhod.srednyaya.tip = net` у S1 и S2; N15 — `napravleniya = obe`; N16 — `otbor.n_sil = 3`; семейства — из таблицы карточки.
- Образцы круга 12: `KRUG_12_opredeleniya.md`, `tests/test_kontr_pr_krug12_karta.py`.
- Тест: как в круге 12, включая проверку «блоки `S1` и `S2` не равны ни одному прежнему варианту кругов 1–12 с тем же `den` и `dividendy`» и загрузку каждого варианта движком (`variant.zagruzit` без ошибки).
- **Счёт не запускать.** Вариант, который движок не принимает (ошибка загрузки при `1w`), — назвать в отчёте, карточку и движок не править.
- Гейты — `GATES_K15_13a.md`: G1 16 JSON = карточка (тест); G2 список, 565, два ключа; G3 толкования; G4 мутанты; G5 нет повторов прежних правил; G6 только новые файлы, счёт не запускался.
