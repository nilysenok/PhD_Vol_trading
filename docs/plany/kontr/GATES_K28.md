# GATES K28 — блоки `nochnoj` (ночной возврат) и `razryv_otkr` (разрыв на открытии), 10-минутные бары, 06.12.2026

Задание: `zadaniya/K28_vnutridnevnye.md`. Контракты: `pravila/KARTOCHKA_16.md` (`nochnoj`), `pravila/KARTOCHKA_17.md` (`razryv_otkr`), «Определение нового блока». Все CHECK — из корня копии `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_kontr`.
Файлы тестов: `tests/test_kontr_pr_k28_*.py` (+ помощник `tests/kontr_pr_k28.py`). EVIDENCE — вывод команд после завершения кода (07.12.2026).

## G1 — `nochnoj`: оценки, сигнал, известный ответ руками, оба исполнения, мутанты
CHECK: `python3 -m pytest tests/test_kontr_pr_k28_nochnoj.py -q -p no:cacheprovider`
EXPECT: все passed (z и polosa независимой формулой; сделки и дневной net руками при обоих исполнениях; мутанты «последний бар виден при следующем баре», «в окно σ входит день D» пойманы)
EVIDENCE: `12 passed in 0.56s`

## G2 — `nochnoj`: выходы `otkrytie` и `bar`, нет бара, дивиденд через ночь
CHECK: `python3 -m pytest tests/test_kontr_pr_k28_nochnoj_vyhod.py -q -p no:cacheprovider`
EXPECT: passed (выход по открытию и по закрытию бара; запасные правила; нет окна, σ = 0, короткий день — в G1; дивиденд при dividendy true и false; мутант «выход по закрытию первого бара» пойман)
EVIDENCE: `12 passed in 0.49s`

## G3 — `razryv_otkr`: оценки, сигнал, длинная и короткая, известный ответ руками, оба исполнения, мутанты
CHECK: `python3 -m pytest tests/test_kontr_pr_k28_razryv.py -q -p no:cacheprovider`
EXPECT: passed (z и polosa независимой формулой; сделки руками; мутанты «вход по открытию при следующем баре», «знак короткой перепутан» пойманы)
EVIDENCE: `13 passed in 0.56s`

## G4 — `razryv_otkr`: выход по уровню и по времени, нет переноса через ночь
CHECK: `python3 -m pytest tests/test_kontr_pr_k28_razryv_vyhod.py -q -p no:cacheprovider`
EXPECT: passed (уровень внутри бара, бар открылся за уровнем, время, запасной бар; позиция не переносится; мутанты «позиция переносится через ночь», «уровень от закрытия дня D» пойманы)
EVIDENCE: `15 passed in 0.51s`

## G5 — фильтры `rynok`, `trend` по дню D−1, мутант
CHECK: `python3 -m pytest tests/test_kontr_pr_k28_filtry.py -q -p no:cacheprovider`
EXPECT: passed; мутант «фильтр рынка берёт день D» пойман у обоих блоков
EVIDENCE: `6 passed in 0.55s`

## G6 — честность обоих блоков
CHECK: `python3 -m pytest tests/test_kontr_pr_k28_chestnost.py -q -p no:cacheprovider`
EXPECT: passed (порча баров бумаги и индекса после момента решения не меняет решений; контроль значимости — порча до момента решения меняет)
EVIDENCE: `8 passed in 0.59s`

## G7 — кэш
CHECK: `python3 -m pytest tests/test_kontr_pr_k28_kesh.py -q -p no:cacheprovider`
EXPECT: passed (общий источник в двух порядках = свежий, 56 пар; мутант кэша без ключа ловится)
EVIDENCE: `58 passed in 1.10s`

## G8 — ошибки загрузки, допуски, хэш
CHECK: `python3 -m pytest tests/test_kontr_pr_k28_oshibki.py -q -p no:cacheprovider`
EXPECT: passed (ошибки по спискам контрактов; блок входит в хэш, null — нет; хэши вариантов кругов 1–15 равны записанным; примеры JSON из DVIZHOK читаются)
EVIDENCE: `92 passed in 0.68s`

## G9 — регресс кругов 1–15 побайтно, хэши прежних вариантов
CHECK: для n = 1…15: `python3 -m moex_volatility.kontr.pravila.krug --karta $n --out <scratchpad>/k28/reg/k$n` (по 3 процесса), затем `cmp -s` каждого `KRUG_<N>*.csv` с `docs/plany/kontr/pravila/`; хэши — тест G8
EXPECT: расхождений 0
EVIDENCE: `karta 1…15 rc=0` (39,6 с); `cmp_ok=99 cmp_diff=0`; хэши — `test_hesh_variantov_kartochek_1_15_raven_zapisannomu_v_tablicah` passed (G8)

## G10 — ворота на синтетике и круг на синтетике с каждым блоком
CHECK: `python3 -m pytest tests/test_kontr_pr_k28_vorota.py -q -p no:cacheprovider`
EXPECT: passed (ворота и круг = прямой расчёт `schitat_variant`; настоящие данные не читаются)
EVIDENCE: `4 passed in 9.63s`

## G11 — все тесты `test_kontr_pr_*` зелёные
CHECK: `python3 -m pytest tests/test_kontr_pr_*.py -q -p no:cacheprovider`
EXPECT: `N passed` (до K28 было 1751), 0 failed
EVIDENCE: `1971 passed, 4 warnings in 126.81s` (1751 + 220 новых; предупреждения — прежний RuntimeWarning в `test_kontr_pr_k27_vorota`)

## G12 — состав изменений; круги 16, 17 и ворота на настоящих данных не запускались
CHECK: `git status --short`
EXPECT: только файлы владения (`moex_volatility/kontr/pravila/*.py`, `tests/*k28*`, `DVIZHOK.md`, `GATES_K28.md`) и прежние `??`; пробные варианты — вне списков, во временном каталоге, числа не записаны
EVIDENCE: изменены `DVIZHOK.md` (раздел «Дополнение K28»), `pokazateli_schet.py`, `variant.py` (500 строк); новые `nochnoj.py`, `razryv_otkr.py`, `vnutridnevnye.py`, `tests/kontr_pr_k28.py`, девять `tests/test_kontr_pr_k28_*.py`, `GATES_K28.md`; `GATES_V23.md`, `VERIFY_KRUG_15.md` — проверяющего, не тронуты. Пробные `ZZ16`, `ZZ17` (карта 99) — только `moex_volatility/kontr/pravila` разработка, выходы в scratchpad, `vorota/` не читался, сценарий ворот на настоящих данных не запускался.
