# Задание K15-9a — варианты круга 9 в JSON, толкования, тест-сверка (БЕЗ счёта) — 06.12.2026 18:10

Форма, запреты, гейты и отчёт — **как в `docs/plany/kontr/zadaniya/K15_krug_8_json.md`** (прочитать целиком), с заменами:
- Карточка: `docs/plany/kontr/pravila/KARTOCHKA_9.md` (записана до счёта — не менять).
- Владение (только новые файлы): `docs/plany/kontr/pravila/varianty/I01.json` … `I26.json`, `varianty/KARTOCHKA_9.json`, `docs/plany/kontr/pravila/KRUG_9_opredeleniya.md`, `tests/test_kontr_pr_krug9_karta.py`, `docs/plany/kontr/GATES_K15_9a.md`.
- `KARTOCHKA_9.json`: `{"karta": 9, "varianty": ["I01", …, "I26"], "popytka_nachalo": 401, "opredelenie": "s_dividendami", "shkala": "kalendarnaya"}`.
- Толкования — с Р106. Обязательно записать: поле фильтра рынка и его окно (образцы `varianty/G20.json`, `C08.json`); `dop.rezhim_vol_max` / `rezhim_vol_min` (образец `varianty/E05.json`); `ansambl` — пути полей и базовые значения (образцы `varianty/F03.json`, `F04.json`, `KRUG_6_opredeleniya.md`; у I16 фильтр рынка общий для всех членов); стоп и цель (`vyhod.stop_atr`, `cel_atr`, `atr_okno` 14; образцы — варианты круга 1 со стопом, найди по `stop_atr`); объём (`obem.min_obem`, `obem.max_obem`; образцы — варианты кругов 1–2 с `obem`); блок З — выход `net` у S1 и S2 (как H27); семейства.
- Образцы круга 8: `varianty/H07.json`, `H10.json`, `H27.json`, `KRUG_8_opredeleniya.md`, `tests/test_kontr_pr_krug8_karta.py`.
- Тест: сверка каждого поля каждого I-файла с ожиданием из текста карточки; загрузка 26 вариантов; число и значения членов ансамблей (8, 6, 8); хэши 26 вариантов различны и отличны от E, G, H; мутанты сверки пойманы.
- **Счёт не запускать.** Если карточка требует того, чего поля движка не выражают (например, ансамбль несовместим с каким-то полем), — не обходи: назови вариант и поле в отчёте.
- Гейты — `GATES_K15_9a.md`: G1 26 JSON = карточка (тест); G2 список, 401, два ключа; G3 толкования; G4 мутанты; G5 только новые файлы, счёт не запускался.
