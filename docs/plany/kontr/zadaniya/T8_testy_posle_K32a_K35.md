# Задание T8 (тестировщик) — три прежних теста после K32a и K35 — 07.12.2026 16:26 (по `date`)

Копия: `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_kontr`, ветка `gl3-v-kontr`. Не коммитить. Запись — только Write/Edit. Код движка (`moex_volatility/`) не править. Данные с датой ≥ 2022 руками не читать (тесты ставки читают только ряд ставки — это разрешено).

## Владение
`tests/test_kontr_pr_dannye_stavka.py`, `tests/test_kontr_pr_k25_oshibki.py`, `docs/plany/kontr/GATES_T8.md`.

## Что упало и почему
1. `test_kontr_pr_dannye_stavka.py::test_na_2022_plus_pobitno_ravna_prezhnej`, `::test_ravenstvo_ne_zavisit_ot_dat_do_2022` — лист K32a по слову владельца (К-034: «основной ряд это ключевая ставка по датам вступления, прежний ряд рядом») сделал умолчанием `stavka_razrabotka.stavka(daty)` основной ряд; прежний ряд — `stavka(daty, ryad="prezhnij")`. Тесты проверяют побитное равенство прежнему ряду «потолок» на 2022+. Правка: те же проверки — для `ryad="prezhnij"` (смысл теста сохраняется: прежний ряд побитно прежний). Ни один `assert` не удалять и не ослаблять.
2. `test_kontr_pr_k25_oshibki.py::test_hesh_kartochek_bez_rang_raven_prezhnemu` — эталон `hesh_do_k25` строится из `asdict(v)` и не знает нового ключа `dop.obem_z = null` (лист K35; из настоящего хэша варианта `null` исключается — см. `DVIZHOK.md`, «Дополнение K35», и тесты `tests/test_kontr_pr_k35_hesh.py`). Правка — по образцу того, как этот же тест уже обходит более поздние ключи с умолчанием `null` (если такой обход в файле есть; если нет — убрать из эталонного словаря ключи со значением `null`, которых не было до K25, явным списком). Проверка «хэш прежних карточек равен прежнему» должна остаться и остаться строгой.

## Гейты (`GATES_T8.md`)
G1 три теста зелёные; G2 `git diff -- tests/test_kontr_pr_dannye_stavka.py tests/test_kontr_pr_k25_oshibki.py | grep "^-" | grep -v "^---" | grep -c assert` — число и объяснение каждой изменённой строки с `assert` (удалённых без замены — 0); G3 мутант: если `stavka(..., ryad="prezhnij")` вернёт основной ряд — тест 1 падает (показать); если `null`-ключ начнёт входить в настоящий хэш — тест 2 или тесты K35 падают (показать); G4 `python3 -m pytest tests/test_kontr_pr_*.py -q -p no:cacheprovider` зелёный; G5 правлены два файла тестов.

## Отчёт (≤ 120 слов)
