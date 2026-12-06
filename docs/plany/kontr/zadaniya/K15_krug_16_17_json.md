# Задание K15-16a / K15-17a — варианты кругов 16 и 17 в JSON, толкования, тесты-сверки (БЕЗ счёта) — 07.12.2026 00:18

Форма, запреты, гейты и отчёт — **как в `docs/plany/kontr/zadaniya/K15_krug_15_json.md`** (прочитать целиком вместе с формами, на которые оно ссылается). Задание одно, исполнителей двое: каждый делает **один** круг (какой — в сообщении дирижёра) и не трогает файлы другого.

## Круг 16 (ночной возврат)
- Карточка: `docs/plany/kontr/pravila/KARTOCHKA_16.md` (не менять). Блок `nochnoj` — `DVIZHOK.md`, «Дополнение K28» (пример JSON там же).
- Владение (только новые файлы): `docs/plany/kontr/pravila/varianty/R01.json` … `R12.json`, `varianty/KARTOCHKA_16.json`, `docs/plany/kontr/pravila/KRUG_16_opredeleniya.md`, `tests/test_kontr_pr_krug16_karta.py`, `docs/plany/kontr/GATES_K15_16a.md`.
- `KARTOCHKA_16.json`: `{"karta": 16, "varianty": ["R01", …, "R12"], "popytka_nachalo": 653, "opredelenie": "s_dividendami", "shkala": "kalendarnaya"}`.
- Толкования — с Р181 (до Р195). Обязательно: S1 — `nochnoj.sila = z` с порогом столбца «порог S1»; S2 — `nochnoj.sila = polosa` с порогом столбца «порог S2»; `okno` одинаково у S1 и S2; «открытие» — `vyhod = otkrytie`; «первые 10 минут» — `vyhod = bar`, `vyhod_vremya = "09:50"`; «первый час» — `vyhod = bar`, `vyhod_vremya = "10:40"`; `tf_signala = tf_vhoda = 10m`, `sessii = osnovnaya`, `den = osnovnaya`, длинные, `vyhod.srednyaya.tip = net`; «рынок 200» — блок `rynok` как у `varianty/I06.json`; «тренд 200» — `trend`: `po_trendu`, `1d`, 200; семейства — из таблицы карточки.

## Круг 17 (разрыв на открытии)
- Карточка: `docs/plany/kontr/pravila/KARTOCHKA_17.md` (не менять). Блок `razryv_otkr` — `DVIZHOK.md`, «Дополнение K28».
- Владение (только новые файлы): `docs/plany/kontr/pravila/varianty/T01.json` … `T12.json`, `varianty/KARTOCHKA_17.json`, `docs/plany/kontr/pravila/KRUG_17_opredeleniya.md`, `tests/test_kontr_pr_krug17_karta.py`, `docs/plany/kontr/GATES_K15_17a.md`.
- `KARTOCHKA_17.json`: `{"karta": 17, "varianty": ["T01", …, "T12"], "popytka_nachalo": 677, "opredelenie": "s_dividendami", "shkala": "kalendarnaya"}`.
- Толкования — с Р196. Обязательно: S1 — `razryv_otkr.sila = z`, S2 — `polosa`, пороги из столбцов; «обе» — `napravleniya = obe`, «длинные» — `dlinnye`; «закрытие дня» — `vyhod_vremya = null`; «12:00» — `vyhod_vremya = "11:50"`; «уровень `cel`» — `cel` у S1 и S2 одинаковый, `vyhod_vremya = null`; `okno` одинаково у S1 и S2; `tf_signala = tf_vhoda = 10m`, `sessii = osnovnaya`, `den = osnovnaya`, `vyhod.srednyaya.tip = net`; «рынок 200» — блок `rynok` как у `varianty/I06.json`; семейства — из таблицы карточки.

## Общее
- Образцы: `KRUG_15_opredeleniya.md`, `tests/test_kontr_pr_krug15_karta.py`.
- Тест: как в круге 15 (сверка с таблицей карточки, мутанты, «блоки `S1` и `S2` не равны ни одному прежнему варианту», загрузка каждого варианта движком без ошибки). В сверке повторов не считай повтором вариант соседнего круга, создаваемый параллельно.
- **Счёт не запускать. Код движка (`moex_volatility/`) не править.**
- Гейты — в своём файле: G1 12 JSON = карточка (тест); G2 список, № первой попытки, два ключа; G3 толкования; G4 мутанты; G5 нет повторов прежних правил; G6 только новые файлы своего круга, счёт не запускался, `git status --short moex_volatility/kontr/pravila` пуст.
