# GATES K44 — движок круга 29: `razryv_otkr.obem_otkr`, `vchera`, `vchera_sigma` (08.12.2026)

Задание: `docs/plany/kontr/zadaniya/K44_K43.md` (форма — K42/K41/K39/K38/K37). Контракт: `KARTOCHKA_29.md`, «Определение новых полей». Не коммитить. Гейты записаны до первой правки кода; EVIDENCE — после прогона.

## G1 новые тесты зелёные
CHECK: `python3 -m pytest tests/test_kontr_pr_k44_*.py -q -p no:cacheprovider`
EXPECT: все passed, 0 failed
EVIDENCE: `125 passed` (`_obem` 24, `_vchera` 15, `_chestnost` 36, `_hesh` 33, `_mutanty` 17) — ЗАКРЫТ

## G2 мутанты падают (≥ 2 на поле; обязательные: окно включает день D; вход по открытию при фильтре объёма)
CHECK: `python3 -m pytest tests/test_kontr_pr_k44_mutanty.py -v -p no:cacheprovider`
EXPECT: все passed (мутант пойман)
EVIDENCE: `17 passed`: `obem_otkr` 8 (окно включает день D, окно на день раньше, среднее вместо медианы, `maks` / `min` перепутаны, граница исключена, нулевая медиана допускается, вход по открытию первого бара, цель в первом баре не отменяет) + `vchera` / `vchera_sigma` 7 (вчерашний день в окне σ, ddof 0, `po` / `protiv` перепутаны, r = 0 допускается, доходность позавчера, `maks` / `min` σ перепутаны, разрыв по закрытию дня D) + 2 «настоящий даёт ожидаемое» — ЗАКРЫТ

## G3 весь набор `test_kontr_pr_*` (было 3433 passed)
CHECK: `python3 -m pytest tests/test_kontr_pr_*.py -q -p no:cacheprovider -W ignore`
EXPECT: 0 failed (чужие красные K43 назвать)
EVIDENCE: `3582 passed in 237.85s` (3433 + 125 K44 + 24 K43), 0 failed. Первый прогон дал 3 красных (два мутанта `k37_mutanty` искали строку `dl, kr = dl & ok, kr & ok` единственной в `razryv_otkr.py` — переименовал свои переменные в `otb`; `test_opisanie_polej_polnoe_i_v_dokumente` требовал в DVIZHOK.md пути полей — добавлены), после правки 0 — ЗАКРЫТ

## G4 регресс кругов 1–28 побайтно (двумя половинами параллельно)
CHECK: `sh <scratchpad>/regress.sh 1 14 …` и `15 28 …`
EXPECT: `plohih priznak: 0`
EVIDENCE: 1–14: `sravneno fajlov: 90; plohih priznak: 0`; 15–28: `sravneno fajlov: 136; plohih priznak: 0` (всего 226). После регресса единственная правка кода — переименование локальной переменной (`ok` → `otb`), тесты кругов — в полном прогоне G3 — ЗАКРЫТ

## G5 хэши прежних вариантов не изменились; `null` новых полей в хэш не входит; описание полей полное
CHECK: `python3 -m pytest tests/test_kontr_pr_k44_hesh.py tests/test_kontr_pr_k42_hesh.py -q -p no:cacheprovider`
EXPECT: passed
EVIDENCE: `k44_hesh` — хэш вариантов кругов 1–28 (≥ 440) равен записанному в `KRUG_<N>.csv`; `null` трёх полей в хэш не входит, значения меняют (9 разных хэшей); 14 ошибок загрузки; несовместимость с `podtverzhdenie` / `stop` / `otn_10` — 9 сочетаний; `ves` и обе силы — можно — ЗАКРЫТ

## G6 честность: порча баров после момента решения и будущих дней не меняет отбор
CHECK: `python3 -m pytest tests/test_kontr_pr_k44_chestnost.py -q -p no:cacheprovider`
EXPECT: passed
EVIDENCE: `36 passed` — `obem_otkr`: порча баров 1…11 дня D (при e = 1 у бара 1 только high / low / close), их объёма и следующих дней — вход тот же (5 зёрен × 2 × 2 стороны); `vchera` / `vchera_sigma`: порча после открытия — допуск тот же (5 зёрен × 2 + 1); контроли: объём первого бара, закрытие бара 0, закрытие D−1, день окна σ — результат меняют — ЗАКРЫТ

## G7 единицы объёма в окне разработки не меняются
CHECK: `PYTHONPATH=. python3 <scratchpad>/k44/vtbr_obem.py`, `vtbr_data.py`, `obem_skachki.py` (данные разработки)
EXPECT: медианный объём первого бара по месяцам без скачка в разы либо названа дата скачка
EVIDENCE: **скачок есть**: VTBR — объём первого бара 29.05.2015 4,4·10⁹, 01.06.2015 8,3·10⁶ (≈ ×300, цена непрерывна ~400); у всех 17 бумаг тот же скачок в 27.05–10.06.2015 (×14–480). Не исправлено, записано в DVIZHOK.md; дни до 2018 (прогрев) — ЗАКРЫТ (с находкой)

## G8 пробные прогоны на данных разработки (временные JSON; только числа сделок)
CHECK: `PYTHONPATH=. python3 <scratchpad>/k44/probe_schet.py` (база AF05, отбор у обеих стратегий, `maks_signalov` 5, `cel` 0,5)
EXPECT: сделок > 0; S1 / S2 по всем условиям
EVIDENCE: без отбора 79 / 83; `maks` 1,0 — 2 / 3; 1,5 — 3 / 4; 2,5 — 3 / 5; `min` 1,5 — 75 / 78 («закрытие t»; «следующий бар»: 2/3, 3/4, 3/5, 76/79); `vchera` po 45 / 41, protiv 32 / 40; `vchera_sigma` `maks` 1,0 — 43 / 48, `min` 1,0 — 36 / 35 (оба исполнения одинаково) — ЗАКРЫТ

## G9 DVIZHOK.md, «Дополнение K44»
CHECK: `grep -n "Дополнение K44" docs/plany/kontr/pravila/DVIZHOK.md`
EXPECT: раздел есть
EVIDENCE: раздел есть; `test_opisanie_polej_polnoe_i_v_dokumente` passed в G3 — ЗАКРЫТ

## G10 владение и размер файлов
CHECK: `git status --short`; `wc -l` изменённых `.py`
EXPECT: только файлы владения K44; каждый ≤ 500 строк (`variant.py` не растёт)
EVIDENCE: изменены `razryv_otkr.py` (237), `variant_proverki.py` (50), `DVIZHOK.md`; новые `obem_otkr.py` (60), `vchera.py` (64), `tests/kontr_pr_k44.py` (80), `tests/test_kontr_pr_k44_*.py` (5 файлов ≤ 134 строк), `GATES_K44.md`; `variant.py` не тронут (500). Остальные изменения в статусе — K43 (`paket*`, `para_smesh`, `vorota_ustoj_schet`, `PAKET_AF05*`, `PARA_*`) — ЗАКРЫТ
