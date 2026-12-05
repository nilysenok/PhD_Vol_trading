# GATES — K11, круг 8 (варианты U01–U08, попытки 235–258), 05.12.2026 02:30

Копия: `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_kontr`, ветка `gl3-v-kontr`. Задание: `zadaniya/K11_krugi78.md` (+ `K10_krugi456.md`). Карточка: `chestnyj/KARTOCHKA_7_8.md`. Владение: `moex_volatility/kontr/chestnyj/krug8*.py`, `tests/test_kontr_ch_krug8_*.py`, `docs/plany/kontr/chestnyj/KRUG_8*`, этот файл. Существующие файлы не правятся.

## G1 — существующие файлы не изменены (только новые, мои)
CHECK: `git status --short | grep -v '^??' | wc -l` (до первой правки — 0 изменённых отслеживаемых файлов, 72 неотслеживаемых; в каталоге `out/` — кэш, неотслеживаемый) и `git status --short | grep '^??' | grep -E 'krug8|krug_8|KRUG_8|K11_8'`
EXPECT: 0 изменённых отслеживаемых файлов; из неотслеживаемых новые — только `krug8*`, `test_kontr_ch_krug8_*`, `KRUG_8*`, `GATES_K11_8.md`, каталог кэша `out/`
EVIDENCE: 05.12 02:51: первая команда — `0`; вторая — 26 путей: 9 файлов `krug8*.py`, 3 `tests/test_kontr_ch_krug8_*.py`, 12 файлов `KRUG_8*`, `GATES_K11_8.md`, `moex_volatility/kontr/out/` — других нет. ЗАКРЫТ.

## G2 — все 8 вариантов × 3 исполнения в `KRUG_8.csv`
CHECK: `python3 -m pytest tests/test_kontr_ch_krug8_tablica.py -q -k gotovye` (читает готовые `KRUG_8*.csv`)
EXPECT: 24 строки, попытки 235…258, варианты U01…U08 × (закрытие d, открытие d+1, закрытие d+1), мера и планка пересчитываются из показателей, вырожденность пересчитывается из экспозиций
EVIDENCE: `2 passed, 11 deselected in 2.21s` (05.12 02:52); `wc -l KRUG_8.csv` = 25 (24 + заголовок), попытки 235–258. ЗАКРЫТ.

## G3 — честность каждого из 8 видов; мутанты окна пойманы
CHECK: `python3 -m pytest tests/test_kontr_ch_krug8_chestnost.py -q`
EXPECT: порча всех цен с первой сессии Y и порча только первой сессии Y не меняют набор, оценки, ключи ранжирования, порог U03, флаг резерва U08 и ни один из 50 розыгрышей U07 (все 8 видов); мутанты «окно включает последнюю сессию Y−1» и «окно включает год Y» пойманы для каждого вида; мутанты дневного ряда (U01, U02), годовых ячеек (U01–U07), входов окна (U08) пойманы; наборы на чистом кубе не пусты
EVIDENCE: `59 passed in 12.71s` (05.12 02:52); счётчик: «честность U01…U08: да, Z03*: да» (`out/krug8_2026-12-05/run.log`). ЗАКРЫТ.

## G4 — таблицы и `KRUG_8_itog.md`
CHECK: `ls docs/plany/kontr/chestnyj/KRUG_8*` после счёта
EXPECT: `KRUG_8_opredeleniya.md`, `KRUG_8.csv`, `KRUG_8_svodka.csv`, `KRUG_8_tablica.md`, `KRUG_8_luchshij_tikery.csv` (17 × 2 × 3 = 102 строки), `KRUG_8_parametry.csv`, `KRUG_8_luchshij_dsr.csv` (N = 258, `popytok_v_dispersii` = 231), `KRUG_8_protiv_sluchajnogo.csv` (24 строки), `KRUG_8_nichi.csv` (24 строки), `KRUG_8_yakor.csv`, `KRUG_8_u07_povtory.csv` (150 строк), `KRUG_8_itog.md`
EVIDENCE: все 12 файлов на месте; `wc -l`: tikery 103 (102 + заголовок), protiv 25, nichi 25, u07_povtory 151, yakor 4, dsr 9 (4 строки × 2 стратегии + заголовок: U01, Z03, X07, V01), parametry 409 (U01: строка на клетку 136 × 3). ЗАКРЫТ.

## G5 — свои тесты зелёные
CHECK: `python3 -m pytest tests/test_kontr_ch_krug8_*.py -q` (полный `tests/test_kontr_*.py` не гонять)
EXPECT: все passed, 0 failed
EVIDENCE: `99 passed in 13.47s` (05.12 02:52). ЗАКРЫТ.

## G6 — якорь Z03: «50 лучших по t, усреднение, ничьи по меньшему индексу» через код круга 8 даёт строки Z03 из `KRUG_5.csv` (все три исполнения)
CHECK: счётчик пишет `KRUG_8_yakor.csv` (26 числовых столбцов, планка, вырожденность, ничьи) и останавливается, если расхождение ≥ 1e-9; `python3 -m pytest tests/test_kontr_ch_krug8_tablica.py -q -k yakor`
EXPECT: 3 строки, максимальное расхождение < 1e-9 по всем столбцам KRUG_5.csv (Z03) и по `KRUG_5_nichi.csv` (Z03)
EVIDENCE: `KRUG_8_yakor.csv`: максимальное расхождение 8,9e-16 / 3,6e-15 / 1,8e-15, ok = True ×3, мера 85,983745 / 94,962894 / 96,545953 (= KRUG_5.csv), доля клеток с равными оценками 0,294118 / 0,352941 / 0,323529 (= KRUG_5_nichi.csv); `1 passed` (тест `yakor`, который на сдвиге 1e-6 падает). ЗАКРЫТ.

## G7 — определения записаны до счёта и не менялись после первого счёта
CHECK: `stat -f %m` определений и первого файла кэша выбора `u8_*.pkl`
EXPECT: mtime определений < mtime первого `u8_*.pkl`
EVIDENCE: определения 1796427004 (02:30), первый кэш 1796427590 (02:40); после счёта дописан только раздел «Дополнение 05.12.2026 02:52» (определения не менялись). ЗАКРЫТ.

## G8 — число попыток и дисперсия DSR
CHECK: `KRUG_8_luchshij_dsr.csv`: столбцы `N_popytok`, `popytok_v_dispersii`
EXPECT: N_popytok = 258; popytok_v_dispersii = 231 (54 + 39 + 36 + 30 + 27 + 21 прежних таблиц + 24 своих; у W13 и U07 — медианы)
EVIDENCE: тест `test_gotovye_pomoshchnye_tablicy` (passed): `(s.N_popytok == 258).all()` и `(s.popytok_v_dispersii == 231).all()`; `test_popytki_sharpe_dlya_DSR_231_popytka` (passed). ЗАКРЫТ.

## G9 — ограничения исполнения
CHECK: процессов одновременно не более 3 (родитель + 2 рабочих); ни одного обращения к данным ≥ 2026-03-02; B, C, D не считались; без сети; heredoc / `cat >` / `sed -i` / `tee` / `rm -r` / `python -c` с записью не использовались
EXPECT: соблюдено (проверка — по журналу команд сессии)
EVIDENCE: `ps` во время счёта — 3 процесса (родитель 33687 и два рабочих); файлы создавались и правились только Write/Edit; пробные скрипты — в каталоге сессии, только чтение; куб читается с границей `date < 2026-03-02`; после счёта процессов `krug8` нет. ЗАКРЫТ.

## ABANDON (только с причиной; гейт не удалять и не переписывать)
(нет)

## Реестр
закрыто 9 из 9; ABANDON: 0; pending: 0
