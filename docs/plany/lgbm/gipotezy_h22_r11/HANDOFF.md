# HANDOFF — лист В18-STAC (H22-61, H22-62, H22-63): обучения идут в фоне, счёт и отчёт — после них (05.12.2026)

Не помещается в время сессии (810 обучений при нагрузке машины 50–70: ≈ 10–13 моделей в минуту; шаги 2020 / 2021 — 55–75 секунд на модель). Ничего не сокращено: код, карточки, регистрация, известные ответы, тесты готовы; обучения продолжает возобновляемый цикл.

## Состояние (на 14:03 МСК)
- Регистрация карточек: 13:35:53 (`REGISTR.md`); известные ответы пройдены (`GATES.md`, G3); первое обучение кандидата 13:37:43; **208 из 810** готово (все — H22-61: шаги 2017…2019 целиком, 2020 в работе).
- Фон: 5 процессов `bash docs/plany/lgbm/gipotezy_h22_r11/fit_loop.sh K 5` (K = 0…4), у каждого `n_jobs = 1`, команда ≤ 9 минут, повтор до готовности. Журналы — `data/regen/gl3v_lgbm/h22s/fit_w{K}.log`; ряды — `data/regen/gl3v_lgbm/h22s/`.
- Ожидаемое окончание (оценка по скорости 5–10 моделей в минуту на 14:03; машина занята другими листами, шаги 2020 / 2021 тяжелее): H22-61 ≈ 14:20–14:30, H22-62 ≈ 15:00–15:20, H22-63 (23 входа — много быстрее) вскоре после; в сумме 810 — около 15:00–15:30. Опрос статуса — раз в 10–15 минут.

## Команды (из корня копии `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm`; R = `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v`)
1. Статус: `python3 -W ignore -m models_v2.gl3v.lgbm_h22s --data-root R --status` (готово по ступеням; `stale_files` должно быть 0; `max_tp_fit` ≤ 2019-12-30, `max_date_test` ≤ 2021-11-30).
2. Жив ли цикл: `ps aux | grep fit_loop | grep -v grep` (5 строк). Если нет и готово меньше 810 — перезапуск (процессов ровно 5): `for k in 0 1 2 3 4; do nohup bash docs/plany/lgbm/gipotezy_h22_r11/fit_loop.sh $k 5 > /dev/null 2>&1 & done`. Готовые ряды не пересчитываются; перезапуск безопасен.
3. Счёт по готовым ступеням (ничего не пишет, печатает «частично»): `python3 -W ignore -m models_v2.gl3v.lgbm_h22s --data-root R --table`. При готовых 810 та же команда пишет `STAC_A_odinochnye.csv`, `STAC_B_sravnenie.csv`, `STAC_VERDICT.csv`, `STAC_SVODKA.csv`, `STAC_META.csv` в эту папку и ряды `H22-6x_A8.h22.dev.parquet` в `data/regen/gl3v_lgbm/h22s/`; затем `… --check` (сверка, ожидается `check: OK`). Строка K1 считается автоматически только для ступени, прошедшей (а)–(ж) целиком.
4. Тесты: `python3 -m pytest -q tests/test_gl3v_lgbm_h22s.py tests/test_gl3v_lgbm_vorota_sha.py` (16 + 16 passed на момент записи).

## Точное следующее действие
Дождаться `models_done 270 / 270` у всех трёх ступеней → п. 3 (`--table`, затем `--check`) → закрыть G4, G5, G7, G8, G9 в `GATES.md` (EVIDENCE — вывод команд; G8: `max_tp_fit`, `max_date_test` из `--status`) → дописать числа в `OTCHET_V18_STAC.md` (раздел «Результаты» — из `STAC_SVODKA.csv`, `STAC_VERDICT.csv`, `STAC_B_sravnenie.csv`; правило приёма и ожидание не менять). Если `--status` покажет `stale_files` > 0 — значит, изменился код, входящий в замыкание ключа (`lgbm_h22bag/define.py`, `train.py` и т. д.): разобрать до причины, не пересчитывать молча.

## Что нельзя менять после регистрации
`H22-61.md`, `H22-62.md`, `H22-63.md`, `PORYADOK.md`, `KLASSIFIKACIYA.csv`, `models_v2/gl3v/lgbm_h22s/define.py`, `matrix.py` (sha в `REGISTR.md`, проверяет `--check-cards`). Остальной код листа (`store.py`, `score.py`, `outputs.py`, `known.py`) не входит в реестр, но `store.py` определяет ключи рядов — не менять.
