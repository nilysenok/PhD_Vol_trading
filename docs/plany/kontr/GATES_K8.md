# GATES K8 — круг 2 честного отбора: 13 вариантов карточки 2 × 3 исполнения

Задание: `docs/plany/kontr/zadaniya/K8_krug2.md`. Правила: `docs/plany/kontr/chestnyj/PRAVILA.md` (с дополнением 05.12), карточка: `KARTOCHKA_2.md` (не правятся). Толкования до счёта: `KRUG_2_opredeleniya.md`.
Владение: `moex_volatility/kontr/chestnyj/` (новые модули, строки/функции), `tests/test_kontr_ch_krug2_*.py`, `docs/plany/kontr/chestnyj/KRUG_2*`, раздел «Круг 2» в `KRUGI.md`, этот файл.
Куб (не пересобирается): `moex_volatility/kontr/out/kub/k6_2026-12-04`. Правила полноты: `/Users/nilysenok/Developer/PhD_Vol_trading/.claude/rules/polnota.md`.
Порядок: GATES (этот файл) → `KRUG_2_opredeleniya.md` (до счёта, 00:17 MSK; в нём до счёта правилась только формулировка зерна W13 — SeedSequence вместо последовательных розыгрышей) → код и тесты → счёт (00:25–00:33, 431 с) → таблицы и `KRUGI.md`. Начало работы 05.12.2026 00:14 MSK.

## Гейты

G1. `KRUG_1.csv`, полученный счётчиком `--karta 1` после правок, побайтно равен `docs/plany/kontr/chestnyj/KRUG_1.csv`.
- CHECK: `KONTR_SLOW=1 python3 -m pytest tests/test_kontr_ch_krug2_slow.py -q` (считает круг 1 в временном каталоге и сравнивает байты с docs) и `git diff --stat -- docs/plany/kontr/chestnyj/KRUG_1.csv`
- EXPECT: passed; diff пуст
- EVIDENCE: «1 passed in 163.58s»: счётчик круга 1 вернул 0, и `KRUG_1.csv`, `KRUG_1_rezerv.csv`, `KRUG_1_svodka.csv`, `KRUG_1_tablica.md`, `KRUG_1_parametry.csv`, `KRUG_1_luchshij_tikery.csv` равны файлам из docs побайтно; `git diff --stat -- KRUG_1.csv tests/` — пусто. ЗАКРЫТ.

G2. 13 вариантов × 3 исполнения посчитаны; `KRUG_2.csv` — 39 строк, попытки 55–93, 12 показателей, 12 отклонений, мера, планка, признак честности, столбец «вырожденный»; W13 — медианы и столбцы квантилей.
- CHECK: `python3 -m moex_volatility.kontr.chestnyj.krug --karta 2 --kub moex_volatility/kontr/out/kub/k6_2026-12-04 --out moex_volatility/kontr/out/krug2` и `python3 -m pytest tests/test_kontr_ch_krug2_tablica.py -q`
- EXPECT: код 0; «строк в KRUG_2.csv: 39»; тест passed
- EVIDENCE: счётчик (6 процессов): все 13 «честность: да», «готово за 431 с; строк в KRUG_2.csv: 39»; `test_kontr_ch_krug2_tablica.py` — passed (39 строк, W01–W13, попытки 55–93, отклонения/мера/планка/вырожденность пересчитаны из показателей, W13 — медианы и квантили равны пересчёту из 600 строк повторов). Код возврата проверен по строке «готово» (процесс в фоне). ЗАКРЫТ.

G3. Тест честности для каждого нового вида (плато, общие с допуском, сжатие, Кальмар, наименьшая просадка, допуск бумаги, случайный контроль): порча всех цен с первой сессии года Y и порча только первой сессии Y не меняют набор, веса и допуск; мутанты «окно включает последнюю сессию Y−1», «окно включает год Y», для W11/W12 «допуск смотрит результат года Y» (и «допуск включает последнюю сессию Y−1») пойманы.
- CHECK: `python3 -m pytest tests/test_kontr_ch_krug2_chestnost.py -q`
- EXPECT: passed
- EVIDENCE: «44 passed»: честность W01–W12 (набор, веса, оценки, резерв, допуск) на синтетическом кубе; мутанты окна пойманы для всех 12 видов × 2; мутанты допуска пойманы для W11, W12 × 2; W13 — выбор отрабатывает при kub=None, набор зависит от (повтор, стратегия, бумага, год) и только от них. ЗАКРЫТ.

G4. Тесты на известном ответе (плато, Кальмар, наименьшая просадка, сжатие, общие с допуском, допуск бумаги, быстрая экспозиция = функция фильтра кода, квантили W13, перцентили); пометка вырожденных; таблицы `KRUG_2*` и раздел «Круг 2» в `KRUGI.md` лежат в `docs/plany/kontr/chestnyj/`; `KRUG_1_vyrozhdennye.csv` — там же, `KRUG_1.csv` не изменён.
- CHECK: `python3 -m pytest tests/test_kontr_ch_krug2_*.py -q` и `ls docs/plany/kontr/chestnyj/KRUG_2* docs/plany/kontr/chestnyj/KRUG_1_vyrozhdennye.csv` и `git diff --stat -- docs/plany/kontr/chestnyj/KRUG_1.csv`
- EXPECT: passed; KRUG_2.csv, _rezerv, _luchshij_tikery, _parametry, _luchshij_dsr, _protiv_sluchajnogo (+ _svodka, _dopusk, _w13_povtory, _tablica.md, _opredeleniya.md) и KRUG_1_vyrozhdennye.csv; diff пуст
- EVIDENCE: «75 passed, 1 skipped» (skipped — медленный G1 без KONTR_SLOW); `ls` — 12 файлов (KRUG_2*: 11 + KRUG_1_vyrozhdennye.csv); `git diff --stat -- KRUG_1.csv` пуст; раздел «Круг 2» дописан в `KRUGI.md` (раздел «Круг 1» не менялся: `git diff` показывает только добавленные строки). Известные ответы вручную: Кальмар A 3,6 / B 9,5 (порядок B, A, C, D), наименьшая просадка (B, A, добор D, C), допуск 0,001·299 − 0,0005 при последней строке −10 (честный 1, мутант 0), W08 и плато — сверка с независимым расчётом на numpy и контраст («лучшая комбинация» ≠ «лучшее плато»). ЗАКРЫТ.

G5. Весь набор `tests/test_kontr_*.py` зелёный; существующие тесты не изменены.
- CHECK: `python3 -m pytest tests/test_kontr_*.py -q` и `git diff --stat -- tests/`
- EXPECT: passed; в `tests/` нет изменений существующих файлов (только новые `test_kontr_ch_krug2_*.py`)
- EVIDENCE: «382 passed, 14 skipped in 135.64s» (14 skipped — медленные под KONTR_SLOW=1: 13 прежних + 1 новый); `git diff --stat -- tests/` пуст, новые файлы — `tests/test_kontr_ch_krug2_{chestnost,vybor,tablica,slow}.py`. ЗАКРЫТ.

G6. Лучший невырожденный вариант определён по правилу (основное исполнение, W13 не входит); сравнение с 109,4 %; DSR при N = 93; `KRUG_2_protiv_sluchajnogo.csv` покрывает все варианты кругов 1 и 2 × 3 исполнения.
- CHECK: `python3 -m pytest tests/test_kontr_ch_krug2_tablica.py -q` и просмотр `KRUGI.md`, раздел «Круг 2»
- EXPECT: passed; в разделе «Круг 2» — таблица 13 вариантов, лучший против 109,4 %, медианы, ожидание, число попыток 93
- EVIDENCE: тест passed (лучший = W01, невырожденный; свод совпадает; DSR: 6 строк, N = 93; protiv_sluchajnogo: 93 строки = (18 + 13) × 3; перцентили в [0, 100]); раздел «Круг 2» содержит таблицу, W01 100,4 % против 109,4 %, медианы, квантили W13, «сбылось ли ожидание» (из четырёх пунктов — да / нет / частично / улучшение есть, но не по предсказанной причине), число попыток 93. ЗАКРЫТ.

Реестр: закрыто 6 из 6 (G1–G6). ABANDON нет.
