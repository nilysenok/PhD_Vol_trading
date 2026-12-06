# GATES K25 — блок `rang` (раз в неделю N худших из 17)

Задание `zadaniya/K25_rang.md`, контракт `pravila/KARTOCHKA_14.md` («Определение нового блока»). Команда тестов:
`python3 -m pytest tests/test_kontr_pr_*.py -q -p no:cacheprovider` из корня копии. Прогон 06.12.2026.

| id | результат | CHECK | EXPECT | EVIDENCE |
|---|---|---|---|---|
| G1 | оценки `z`, `polosa` равны независимой формуле (pandas) и известному ответу | `pytest tests/test_kontr_pr_k25_ocenki.py` | passed | 17 passed |
| G2 | отбор: n худших, равенство, `porog`, фильтры, закрытый рынок — пусто; мутанты «лучшие», «рынок не применяется», «отбор каждый день», «бар после L(W)», «`okno` как одна неделя» ловятся | `pytest tests/test_kontr_pr_k25_otbor.py` (+ ocenki) | passed | 9 passed (+ мутанты бар/`okno` — в G1) |
| G3 | позиции, комиссия, дневной net известным ответом руками; мутанты «комиссия при сохранении», «отбор каждый день» ловятся | `pytest tests/test_kontr_pr_k25_pozicii.py` | passed | 14 passed |
| G4 | `max_bar`, бумага без бара в L(W), оба исполнения | `pytest tests/test_kontr_pr_k25_vyhod.py` | passed | 7 passed |
| G5 | честность: порча баров после L(W) не меняет состав и позиции до L(W); контроль значимости; мутант «бар после L(W)» | `pytest tests/test_kontr_pr_k25_chestnost.py` | passed | 13 passed |
| G6 | кэш: общий источник в двух порядках = свежий (72 пары); мутант ключа | `pytest tests/test_kontr_pr_k25_kesh.py` | passed | 76 passed |
| G7 | ошибки загрузки по списку контракта; хэши карточек без `rang` прежние | `pytest tests/test_kontr_pr_k25_oshibki.py` | passed | 36 passed (хэши ≥ 280 карточек, в том числе N01–N16) |
| G8 | `krug --karta 1…12` во временные каталоги: `cmp` с `pravila/KRUG_<N>*.csv` побайтно | `krug --karta N --out <tmp>`, `cmp` по 72 файлам | 0 расхождений | files=72 diff=0 (после последней правки кода) |
| G9 | сценарий ворот и круг на синтетике с `rang` = прямой расчёт | `pytest tests/test_kontr_pr_k25_vorota.py` | passed | 4 passed |
| G10 | все `test_kontr_pr_*` зелёные | полная команда | 0 failed | 1513 passed in 114 s |
| G11 | `git status --short`: только файлы владения; круги 13, 14 и ворота на данных не запускались | `git status --short` | только владение | изменены `variant.py`, `nedelya.py`, `pokazateli_schet.py`, `DVIZHOK.md`; новые — `rang.py`, `rang_schet.py`, тесты K25, этот файл (чужие: файлы K15-13a, `K25_rang.md`, `out/` — до начала работы); на данных считались только `krug --karta 1…12` (регресс) и пробный вариант вне списков N, P |
