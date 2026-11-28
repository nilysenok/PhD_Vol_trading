# ORIGINAL — первоначальные утверждения слайдов (вход генератора `models_v2/gl3v/pres`)

PPTX в проекте нет (`DISS/GATES.md` G1, `DATA/SOSTAV_17.md` п. 1). Ближайший первоисточник текста слайдов 3–7, 13, 14, 16 — сценарий презентации `moex_volatility/scripts/create_presentation_v8.py` (18 слайдов). **Нумерация сценария v8 не совпадает с картой слайдов блока Ж-314 п. 13** (в карте слайд 5 — «Научная новизна», 16 — «Заключение», 24 — «Состав 17 акций»; в v8 новизна — слайд 16, данных — 5–6, заключения и слайдов 24–25 нет). Поэтому тема слайда берётся из карты блока, цитата — из ближайшего по смыслу места v8 с указанием его номера. Слайды 24 и 25: исходный текст — блок Ж-314 п. 6.2 и п. 11.8 (числа — из `DISS/ISHODNYE.csv` через TAB_ITOG).

Формат строки: `<слайд карты> | <файл-источник> | <цитата дословно>`. Генератор проверяет, что каждая цитата дословно есть в своём файле (иначе отказ).

3 | moex_volatility/scripts/create_presentation_v8.py | Разработать гибридную модель (HAR-J + бустинг) и сравнить с HAR-J на трёх горизонтах
3 | moex_volatility/scripts/create_presentation_v8.py | Сформировать 6 стратегий × 4 подхода интеграции прогнозов волатильности
3 | moex_volatility/scripts/create_presentation_v8.py | Оценить экономическую ценность (ΔCE), пороговый капитал Kmin
4 | moex_volatility/scripts/create_presentation_v8.py | Гибридная модель значимо превосходит HAR-J по QLIKE
4 | docs/zadaniya/2026-11-28_gl3_zavershenie_blok.md | Комбинирование эконометрической модели и машинного обучения значимо повышает точность прогнозов волатильности по сравнению с классической эконометрической моделью
4 | moex_volatility/scripts/create_presentation_v8.py | Интеграция прогнозов значимо увеличивает Sharpe МСП
4 | moex_volatility/scripts/create_presentation_v8.py | МСП значимо превосходит IMOEX buy-and-hold
5 | moex_volatility/scripts/create_presentation_v8.py | 1. Гибридная модель HAR-J + бустинг для MOEX (DM p<0,001)
6 | moex_volatility/scripts/create_presentation_v8.py | Период: июнь 2014 – февраль 2026 (>11 лет)
6 | moex_volatility/scripts/create_presentation_v8.py | Исключены: LSRG (587 пропусков), PHOR (272), OGKB (135)
6 | moex_volatility/scripts/create_presentation_v8.py | 17 тикеров: SBER, GAZP, LKOH, GMKN, ROSN, NVTK, MGNT, MTSS,
6 | moex_volatility/scripts/create_presentation_v8.py | ALRS, CHMF, NLMK, PLZL, TATN, VTBR, MOEX, IRAO, SNGS
7 | moex_volatility/scripts/create_presentation_v8.py | QLIKE (тест 2019, 17 тикеров)
7 | moex_volatility/scripts/create_presentation_v8.py | GJR-GARCH: +29–64% хуже HAR-J
7 | moex_volatility/scripts/create_presentation_v8.py | LSTM/GRU: +34–44% хуже бустинга
13 | moex_volatility/scripts/create_presentation_v8.py | Гибрид > HAR-J по QLIKE
13 | moex_volatility/scripts/create_presentation_v8.py | p<0,001
14 | moex_volatility/scripts/create_presentation_v8.py | • Один рынок (MOEX), 17 акций
14 | moex_volatility/scripts/create_presentation_v8.py | • Контрольная выборка 4 года (2022–2025)
24 | docs/zadaniya/2026-11-28_gl3_zavershenie_blok.md | SBER, GAZP, LKOH, ROSN, NVTK, TATN, GMKN, ALRS, MTLR, MGNT, AFLT, MOEX, VTBR, MTSS, RTKM, HYDR, PHOR
25 | docs/zadaniya/2026-11-28_gl3_zavershenie_blok.md | Первоначальная диссертация и слайд 25 презентации:
25 | docs/zadaniya/2026-11-28_gl3_zavershenie_blok.md | | QLIKE | HAR-J | 0,524 | 0,796 | 0,961 |
25 | docs/zadaniya/2026-11-28_gl3_zavershenie_blok.md | | QLIKE | Гибрид | 0,376 | 0,762 | 0,888 |
16 | moex_volatility/scripts/create_presentation_v8.py | 1. Гибридная модель HAR-J + бустинг для MOEX (DM p<0,001)
16 | moex_volatility/scripts/create_presentation_v8.py | Гибрид > HAR-J по QLIKE
