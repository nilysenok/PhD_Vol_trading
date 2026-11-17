# W12-AG — гейты тестировщика (`tests/test_s18_wag_*.py`)

Тестировщик AG, 17.11.2026 (время — `date`: старт 18:24, итоговый прогон 18:38 MSK). Код AG не менялся, боевые `ADMIT.*`, `W12/AG` выходы и `data/regen/harj_struct/W12/` не создавались (проверено `ls` 18:38). Seeds тестов — только 80500…80999 (аудит-диапазон AG): 80500 агрегация, 80501 PIT, 80502 мир «простая модель», 80503 сверка правила выбора, 80510 `run`, 80600…80699 стабы условий допуска, 80700…80704 замок. 63000…63999 не используются (сверяется только объявленный CFG["admit"]). Реальная RV для новых рядов не читается (только сверка склеивания `real_rv` = колонка rv S-RCK, и `--pre` nest/iso автора). Потоки ≤ 4. Запуск: `python3 -W ignore -m pytest tests/test_s18_wag_*.py -q`.

| id | результат | CHECK | EXPECT | EVIDENCE |
|---|---|---|---|---|
| TG1 | q_k из своих баров (40 дней), Σq = RV; w = n·softmax по присутствующим, n = число баров; равные score ⇒ w ≡ 1; LSE устойчив; score причинен; признаки PIT | `pytest tests/test_s18_wag_ver.py` | passed | passed (18:38) |
| TG2 | ΔH по формуле CARD (свой numpy); a = 0 ⇒ ΔH = 0; градиент = численному своей цели; знак потери (восстановление g*) | `pytest tests/test_s18_wag_model.py` | passed | passed (18:38) |
| TG3 | PIT всего пути (бары, цели, «закрыто + 1», блоки λ); AGp, AGo устроены как заявлено | `pytest tests/test_s18_wag_pit.py` | passed | passed (18:38) |
| TG4 | `run`: require до расчёта, отказ при существующем файле, d/t_plus = rck, F > 0, вложение AGe | `pytest tests/test_s18_wag_walk.py` | passed | passed (18:38) |
| TG5 | `wag_chk`: замок до расчёта, повтор отказан, условия = таблица CARD (A-SH диагностика, A-SH0/A-NZ обязательны), только чтение | `pytest tests/test_s18_wag_chk.py` | passed | passed (18:38) |
| TG6 | 42 мутанта в копиях пойманы, контроль стенда зелёный; слепые места `--pre` — xfail strict | `pytest tests/test_s18_wag_mut.py` | passed, 4 xfailed | 42/42 пойманы; 4 xfailed |

Итог полного прогона: 132 passed, 4 xfailed, 90,6 с (18:38). Закрыто 6 из 6.
