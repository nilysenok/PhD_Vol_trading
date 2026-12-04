# GATES K9 — круг 3 честного отбора: 12 вариантов карточки 3 × 3 исполнения

Задание: `docs/plany/kontr/zadaniya/K9_krug3.md`. Правила: `docs/plany/kontr/chestnyj/PRAVILA.md` (с дополнением 05.12), карточка: `KARTOCHKA_3.md` (не правятся). Толкования до счёта: `KRUG_3_opredeleniya.md` (записаны до первого счёта; после счёта не менялись, правились только две опечатки в именах файлов до счёта).
Владение: `moex_volatility/kontr/chestnyj/` (новые `krug3*.py`, строки в `krug_varianty.py`, `krug_vybor.py`, `krug.py`), `tests/test_kontr_ch_krug3_*.py`, `docs/plany/kontr/chestnyj/KRUG_3*`, раздел «Круг 3» в `KRUGI.md`, этот файл.
Куб (не пересобирается): `moex_volatility/kontr/out/kub/k6_2026-12-04`. Правила полноты: `/Users/nilysenok/Developer/PhD_Vol_trading/.claude/rules/polnota.md`.
Порядок: GATES (этот файл) → `KRUG_3_opredeleniya.md` (до счёта) → код и тесты → счёт (260 с, 5 процессов) → таблицы и `KRUGI.md`. Начало работы 05.12.2026 00:50 MSK. Процессов не больше 6 (счётчик — 5 рабочих; медленные тесты — штатные 6, как в K7/K8); B, C, D не считаются; данные не позже 2026-03-02.

## Гейты

G1. `KRUG_1.csv` и `KRUG_2.csv` (и прочие таблицы кругов 1 и 2), полученные счётчиком после правок, побайтно равны файлам из `docs/plany/kontr/chestnyj/`.
- CHECK: `KONTR_SLOW=1 python3 -m pytest tests/test_kontr_ch_krug3_slow.py -q` и `git diff --stat -- docs/plany/kontr/chestnyj/KRUG_1.csv docs/plany/kontr/chestnyj/KRUG_2.csv`
- EXPECT: passed; diff пуст
- EVIDENCE: «2 passed in 630.10s (0:10:30)»: счётчик круга 1 (KRUG_1, _rezerv, _svodka, _tablica.md, _parametry, _luchshij_tikery) и круга 2 (KRUG_2, _rezerv, _svodka, _tablica.md, _dopusk, _w13_povtory, _parametry, _luchshij_tikery) в временных каталогах равны файлам из docs побайтно; `git diff --stat` по `KRUG_1.csv`, `KRUG_2.csv`, `tests/` — пусто. ЗАКРЫТ.

G2. 12 вариантов × 3 исполнения посчитаны; `KRUG_3.csv` — 36 строк, попытки 94–129, 12 показателей, 12 отклонений, мера, планка, признак честности, «вырожденный».
- CHECK: `python3 -m moex_volatility.kontr.chestnyj.krug --karta 3 --kub moex_volatility/kontr/out/kub/k6_2026-12-04 --out moex_volatility/kontr/out/krug3 --processy 5` и `python3 -m pytest tests/test_kontr_ch_krug3_tablica.py -q`
- EXPECT: код 0; «строк в KRUG_3.csv: 36»; тест passed
- EVIDENCE: счётчик: все 12 «честность: да», «готово за 260 с; строк в KRUG_3.csv: 36» (код возврата 0 — по строке «готово»: процесс в фоне); `test_kontr_ch_krug3_tablica.py` — passed (36 строк, X01–X12, попытки 94–129, отклонения/мера/планка/вырожденность пересчитаны из показателей, лучший = свод, DSR N = 129, 129 строк «против случайного»). ЗАКРЫТ.

G3. Тест честности для каждого нового вида (закреплённый сигнал, топ-50, все прибыльные, мягкие веса, редкие сделки) и для сочетаний (X03, X04, X05, X11): порча всех цен с первой сессии года Y и порча только первой сессии Y не меняют набор, веса, оценки и флаг резерва; мутанты «окно включает последнюю сессию Y−1» и «окно включает год Y» пойманы для каждого из 12. Вариант без теста в таблицу не входит.
- CHECK: `python3 -m pytest tests/test_kontr_ch_krug3_chestnost.py -q`
- EXPECT: passed
- EVIDENCE: «48 passed»: честность X01–X12 (12); мутанты окна × 12 вариантов × 2 (24); наборы на чистом синтетическом кубе не пусты (8 новых видов); мутант X12 «входы считаются по году Y» пойман; примитивы X12 (входы, экспозиция окна) не зависят от порчи цен Y, а версии «по году Y» зависят во всех 18 клетках (e × S × бумага); мутант «Шарп года Y вместо окна» пойман для всех 8 новых видов; карта = X01…X12. ЗАКРЫТ.

G4. Тесты на известном ответе (закреплённый сигнал, топ-50, все прибыльные, мягкие веса, редкие сделки; число входов; сборка = прежняя сборка); таблицы `KRUG_3*` и раздел «Круг 3» в `KRUGI.md` (таблица 12 вариантов, лучший невырожденный против 100,4 %, улучшение или нет, медианы, ожидание, число попыток 129, сводная таблица лучших по кругам 1–3).
- CHECK: `python3 -m pytest tests/test_kontr_ch_krug3_*.py -q` и `ls docs/plany/kontr/chestnyj/KRUG_3*`
- EXPECT: passed; KRUG_3.csv, _luchshij_tikery, _parametry, _luchshij_dsr, _protiv_sluchajnogo (+ _rezerv, _svodka, _luchshie_po_krugam, _tablica.md, _opredeleniya.md)
- EVIDENCE: «72 passed, 2 skipped» (skipped — медленные G1 без KONTR_SLOW); `ls` — 10 файлов `KRUG_3*` (KRUG_3.csv, _rezerv, _luchshij_tikery, _parametry, _luchshij_dsr, _protiv_sluchajnogo, _svodka, _luchshie_po_krugam, _tablica.md, _opredeleniya.md); раздел «Круг 3» дописан в `KRUGI.md` (прежние разделы не менялись — правка только в конец файла). Известные ответы (независимый перебор циклами): закреплённый сигнал — 10 лучших внутри блока, лучшее чужого блока не берётся; топ-50 — ничьи на границе по меньшему индексу (45 нулевых строк, берутся индексы 15…49); все прибыльные — {0…4} (нулевой Шарп не входит, пустой набор → позиция 0); мягкие веса — Σ w·p / Σ w, отрицательный вес обнуляется; редкие сделки — допуск, входы, ничья по Шарпу, добор по Шарпу при допущенных < 10; число входов для e = 0, 1, 2 и начала окна 0 / 200 равно перебору; сборка больших наборов побитово равна прежней сборке и `vsya_setka`. ЗАКРЫТ.
  Подложенные ошибки (проверены вручную, затем возвращены; код равен счётному): `sh > 0` → `sh >= 0` — падают 2 теста; порядок ключей X12 «Шарп раньше входов» — 1; отрицательные веса не обнуляются — 1; входы без первой строки окна — 6.

G5. Весь набор `tests/test_kontr_*.py` зелёный; существующие тесты не изменены.
- CHECK: `python3 -m pytest tests/test_kontr_*.py -q` и `git status --short -- tests/`
- EXPECT: passed; в `tests/` только новые `test_kontr_ch_krug3_*.py`
- EVIDENCE: «454 passed, 16 skipped in 292.18s» (16 skipped — медленные под KONTR_SLOW=1: 14 прежних + 2 новых); `git status --short -- tests/` — только четыре новых `tests/test_kontr_ch_krug3_{chestnost,slow,tablica,vybor}.py`. ЗАКРЫТ.

G6. Лучший невырожденный определён по правилу (основное исполнение); DSR при N = 129; `KRUG_3_protiv_sluchajnogo.csv` покрывает все варианты кругов 1–3 × 3 исполнения (129 строк).
- CHECK: `python3 -m pytest tests/test_kontr_ch_krug3_tablica.py -q` и просмотр `KRUGI.md`, раздел «Круг 3»
- EXPECT: passed; в разделе «Круг 3» — таблица 12 вариантов, лучший против 100,4 %, медианы, ожидание, 129 попыток
- EVIDENCE: тест passed (лучший = X07, невырожденный; свод совпадает; DSR: 8 строк = 4 варианта × 2 стратегии, N = 129; protiv_sluchajnogo: 129 строк = (18 + 13 + 12) × 3, перцентили в [0, 100]; luchshie_po_krugam: 9 строк, круг 1 — V07, круг 2 — W01); раздел «Круг 3» содержит таблицу 12 вариантов, X07 93,1 % против 100,4 % (улучшение 7,3 п.п.), медианы, место относительно W13, DSR, «сбылось ли ожидание» (да / частично / да), число попыток 129, сводную таблицу по кругам 1–3. ЗАКРЫТ.

Реестр: закрыто 6 из 6 (G1–G6). ABANDON нет.
