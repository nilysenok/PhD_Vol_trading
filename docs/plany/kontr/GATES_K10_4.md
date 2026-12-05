# GATES K10 — круг 4 «размер и состав набора» (Y01–Y10, попытки 130–159)

Копия `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_kontr`, ветка `gl3-v-kontr`. Задание — `zadaniya/K10_krugi456.md`, карточка — `chestnyj/KARTOCHKA_4_5_6.md`, правила — `chestnyj/PRAVILA.md`, определения — `chestnyj/KRUG_4_opredeleniya.md` (записаны ДО счёта). Файл гейтов написан до первой правки кода.
Владение: `moex_volatility/kontr/chestnyj/krug4*.py`, `tests/test_kontr_ch_krug4_*.py`, `docs/plany/kontr/chestnyj/KRUG_4*`, этот файл. Процессов ≤ 3 (в счёте — 2 рабочих + родитель), полный набор `tests/test_kontr_*.py` не гонялся.

G1. Изменённых существующих файлов нет (только новые).
CHECK: `git status --short | grep -v '^??'`
EXPECT: пустой вывод (все изменения — новые файлы `??`)
EVIDENCE: 05.12 02:01 MSK — вывод пустой (grep rc=1); новые файлы: krug4*.py (6), tests/test_kontr_ch_krug4_*.py (5), GATES_K10_4.md, KRUG_4*. В `git status` присутствуют `??` других кругов (GATES_K10_5/6, KRUG_5/6_opredeleniya) — не мои.

G2. Все 10 вариантов круга × 3 исполнения в `KRUG_4.csv`, попытки 130…159, столбцы как в `KRUG_3.csv`.
CHECK: чтение `KRUG_4.csv` и `KRUG_3.csv` (pandas, без записи): число строк, `popytka`, равенство списка столбцов, число вариантов и исполнений на вариант
EXPECT: 30 строк; popytka = 130…159; список столбцов = столбцам `KRUG_3.csv`; 10 вариантов × 3 исполнения
EVIDENCE: `30 130 159 True True True 10 3` (строк, мин, макс, popytka==130..159, множество столбцов, порядок столбцов, вариантов, минимум исполнений на вариант = 3)

G3. Честность каждого из 10 видов выбора и мутанты.
CHECK: `python3 -m pytest tests/test_kontr_ch_krug4_chestnost.py -q`
EXPECT: порча всех цен с первой сессии Y и порча только первой сессии не меняют набор, оценки, веса, флаг резерва (10 вариантов × 3 исполнения × S1, S2, плюс масштабированные n40/n100); мутанты «окно включает последнюю сессию Y−1» и «окно включает год Y» пойманы для каждого; сравнение не пустое; мутанты «Шарп года Y», «экспозиция по году Y» пойманы; счётчик ставит «нет» нечестному варианту
EVIDENCE: 100 passed (`tests/test_kontr_ch_krug4_chestnost.py`, в составе общего прогона G5: 122 passed, 4 skipped); счётчик: «честность Y01…Y10: да» (`moex_volatility/kontr/out/krug4.log`)

G4. Таблицы круга и итог.
CHECK: `ls docs/plany/kontr/chestnyj/KRUG_4*`; число строк `KRUG_4_luchshij_tikery.csv` (102), `KRUG_4_protiv_sluchajnogo.csv` (30), `N_popytok` в `KRUG_4_luchshij_dsr.csv`; содержание `KRUG_4_itog.md`
EXPECT: все файлы есть; в itog — таблица вариантов (Шарп S1/S2, мера, вырожденный — при трёх исполнениях), лучший невырожденный против 93,1 %, медианы, сбылось ли ожидание, число попыток 159
EVIDENCE: файлы есть (KRUG_4.csv, _tikery 102, _parametry 408 строк, _dsr 6 строк / N = 159, _protiv_sluchajnogo 30, _rezerv, _svodka, _tablica.md, _itog.md, _opredeleniya.md); itog содержит все пункты; лучший Y03, 91,99 % против 93,119837 %

G5. Тесты круга зелёные.
CHECK: `python3 -m pytest tests/test_kontr_ch_krug4_*.py -q`
EXPECT: все passed, без failed
EVIDENCE: `122 passed, 4 skipped` (4 skipped — `test_kontr_ch_krug4_slow.py` без KONTR_SLOW); с `KONTR_SLOW=1 python3 -m pytest tests/test_kontr_ch_krug4_slow.py -q` — `4 passed in 32.26s`

G6. Известный ответ и мутант на главный новый критерий (размер набора N, 1 %, общие по среднему Шарпу, допуск по экспозиции).
CHECK: `python3 -m pytest tests/test_kontr_ch_krug4_vybor.py -q`
EXPECT: каждый критерий даёт ожидаемый набор на синтетике с известным ответом; мутанты (N+1, N=50 вместо заданного, обратный порядок ничьих, 1 % вниз/вверх, ранги вместо среднего Шарпа, одна бумага, допуск ≥ 5 %, допуск снят, < 5 %) дают другой набор и ловятся
EVIDENCE: `9 passed` (в составе общего прогона G5)

G7. Попытки и DSR.
CHECK: тест `test_popytki_159_*`, столбец `N_popytok` в `KRUG_4_luchshij_dsr.csv`
EXPECT: 54 + 39 + 36 + 30 = 159; Шарпов попыток на стратегию 159; при 158 расчёт отказывает
EVIDENCE: тест зелёный (`test_kontr_ch_krug4_tablica.py`, 9 passed); `N_popytok` = [159]

Отступления: нет. Оговорки: (1) размеры 100–500 сопоставимы с мини-сеткой теста честности (K = 432) — добавлены масштабированные n40/n100, чтобы набор был собственным подмножеством; (2) допуск Y10 на синтетике не отсекает ничего при 5 % — тест честности допуска идёт с подменой на «выше медианы» (мутант «экспозиция по году Y» без такой подмены не ловится на мини-кубе); (3) `krug_varianty.KARTY` не расширялся (существующие файлы не правятся) — карта круга 4 в `krug4_varianty.KARTY_4`; (4) кэш выбора круга 4 и таблицы счёта — в `moex_volatility/kontr/out/krug4/` (не коммитится), копии таблиц — в `docs/plany/kontr/chestnyj/`.
