# Задание K15-12a — варианты круга 12 в JSON, толкования, тест-сверка (БЕЗ счёта) — 06.12.2026 19:35

Форма, запреты, гейты и отчёт — **как в `docs/plany/kontr/zadaniya/K15_krug_11_json.md`** (прочитать целиком вместе с формой `K15_krug_8_json.md`, на которую оно ссылается), с заменами:
- Карточка: `docs/plany/kontr/pravila/KARTOCHKA_12.md` (записана до счёта — не менять).
- Владение (только новые файлы): `docs/plany/kontr/pravila/varianty/M01.json` … `M12.json`, `varianty/KARTOCHKA_12.json`, `docs/plany/kontr/pravila/KRUG_12_opredeleniya.md`, `tests/test_kontr_pr_krug12_karta.py`, `docs/plany/kontr/GATES_K15_12a.md`.
- `KARTOCHKA_12.json`: `{"karta": 12, "varianty": ["M01", …, "M12"], "popytka_nachalo": 541, "opredelenie": "s_dividendami", "shkala": "kalendarnaya"}`.
- Толкования — с Р137. Обязательно записать: «тренд — нет» — `trend.rezhim = net`, как у `varianty/J09.json`; фильтр рынка — как у `varianty/I06.json`; образцы баз — `varianty/L01.json` (`ostatok_beta_gruppy`), `L15.json` (`ostatok_dva`), `H01.json` (`ostatok_beta`), `H10.json` (`otnositelno_gruppy`, `otrasli`), `L07.json` (`vse`); M12 — с трендом `po_trendu` 1d 200 и **без** блока `rynok`; семейства.
- Образцы круга 11: `KRUG_11_opredeleniya.md`, `tests/test_kontr_pr_krug11_karta.py`.
- Тест: как в круге 11, включая проверку «блоки `S1` и `S2` не равны ни одному прежнему варианту кругов 1–11 с тем же `den` и `dividendy`».
- **Счёт не запускать.** Вариант, по правилам совпавший с прежним, — назвать парой в отчёте, тест не ослаблять.
- Гейты — `GATES_K15_12a.md`: G1 12 JSON = карточка (тест); G2 список, 541, два ключа; G3 толкования; G4 мутанты; G5 нет повторов прежних правил; G6 только новые файлы, счёт не запускался.
