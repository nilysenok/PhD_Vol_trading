# Задание T64 (тестировщик) — прежний тест, утверждавший запрет `ili` с `polosa` у S2 (время записи — в коммите)

Копия: `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_kontr`, ветка `gl3-v-kontr`. Не коммитить. Запись — только Write/Edit. Код в `moex_volatility/` не менять.

Причина: лист K64 (`docs/plany/kontr/zadaniya/K64_K15_53.md`; `DVIZHOK.md`, «Дополнение K64») снял запрет блока `ili` с `sila` — `polosa` и `polosa_razryva` **у S2** (у S1 запрет остался). Красный прежний тест: `tests/test_kontr_pr_k46_hesh.py::test_oshibki_ili[kw4]` — утверждает ошибку загрузки `ili` `polosa` у S2. Новое поведение покрыто `tests/test_kontr_pr_k64_sochetaniya.py`.

Сделать (по образцу листа T63, `docs/plany/kontr/zadaniya/T63_testy_stop.md`): в `test_oshibki_ili` убрать только случай `kw4`; рядом добавить два утверждения: (1) `ili` с `polosa` у S2 загружается и хэш отличается от варианта без `ili`; (2) то же сочетание **у S1** по-прежнему даёт ошибку загрузки (запрет у S1 не снят) — если такого случая в тестах ещё нет. Прочие случаи не трогать. Проверка: `python3 -m pytest tests/test_kontr_pr_k46*.py tests/test_kontr_pr_k64*.py -q -p no:cacheprovider` — зелёные.

Владение: только `tests/test_kontr_pr_k46_hesh.py` (названная функция и новая рядом). Отчёт ≤ 60 слов.
