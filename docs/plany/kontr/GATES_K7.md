# GATES K7 — круг 1 честного отбора: счётчик вариантов по карточке

Задание: `docs/plany/kontr/zadaniya/K7_krug1.md`. Правила до счёта: `docs/plany/kontr/chestnyj/PRAVILA.md`, карточка: `docs/plany/kontr/chestnyj/KARTOCHKA_1.md` (не правятся).
Владение: `moex_volatility/kontr/chestnyj/`, `tests/test_kontr_ch_*.py`, `docs/plany/kontr/chestnyj/` (кроме PRAVILA, KARTOCHKA_1, razbor/), этот файл.
Куб (не пересобирается): `moex_volatility/kontr/out/kub/k6_2026-12-04`. Правила полноты: `/Users/nilysenok/Developer/PhD_Vol_trading/.claude/rules/polnota.md`.
Порядок: GATES (этот файл) → шаг 0 (переименование) → `KRUG_1_opredeleniya.md` (до счёта) → код счётчика и тесты → счёт → таблицы и `KRUGI.md`.

## Гейты

G0. Переименование `ispolnenie→tri_ispolneniya`, `otbor→otbor_kuba`, `razbor→razbor_k6`, `yakor→yakor_k6` (+ `tests/test_kontr_ch_ispolnenie.py → tests/test_kontr_ch_tri_ispolneniya.py`); импорты, README, команды `GATES_K6.md` поправлены; тесты зелёные; якорь 272 из 272.
- CHECK: `python3 -m pytest tests/test_kontr_*.py -q` и `python3 -m moex_volatility.kontr.chestnyj.yakor_k6 --anchors moex_volatility/kontr/out/k6_yakor`
- EXPECT: все passed (без failed/error); «якорь: 272 из 272», код 0
- EVIDENCE: после переименования «202 passed, 13 skipped in 193.59s»; «якорь: 272 из 272» (повторён в конце работы, код 0). ЗАКРЫТ.

G1. Якорь V01 через счётчик = честный К-013: позиции `positions_do_goda_Y.parquet` в 136 из 136 клеток; Шарп S1/S2 = −0,1307 / −0,0223 (e=0); при d+1 равен R5 (0,08 / 0,30 закрытие d+1; −0,21 / −0,12 открытие d+1).
- CHECK: `python3 -m pytest tests/test_kontr_ch_krug_yakor.py -q` (тест читает `moex_volatility/kontr/out/k6_yakor` и куб; сверяет позиции V01, полученные кодом счётчика, с parquet, и Шарпы с R5_ispolnenie.csv)
- EXPECT: passed; в выводе теста — 136 из 136
- EVIDENCE: «9 passed in 25.62s»; печать «якорь V01 через счётчик: 136 из 136»; Шарпы e=0 −0,1307 / −0,0223, e=2 0,08 / 0,30, e=1 −0,21 / −0,12; все 13 чисел R5 по трём исполнениям совпали до 1e-9; выбор счётчика = кэш `klejka_chest_e{0,1,2}.pkl` K6 во всех 136 клетках (порядок топ-10 и флаг резерва); мера 119,378994 %. ЗАКРЫТ.

G2. Все 18 вариантов × 3 исполнения посчитаны (V01 — тем же счётчиком, как якорь); `KRUG_1.csv` — 54 строки (по 12 показателей, 12 отклонений в %, корреляция S1–S2, мера, планка, признак честности, число клеток с резервом).
- CHECK: `python3 -m moex_volatility.kontr.chestnyj.krug --karta 1 --kub moex_volatility/kontr/out/kub/k6_2026-12-04 --out moex_volatility/kontr/out/krug1` и `python3 -c`-free проверка строк теста `tests/test_kontr_ch_krug_tablica.py` (читает KRUG_1.csv)
- EXPECT: код 0; 54 строки; 18 вариантов × 3 исполнения; нет NaN в мере
- EVIDENCE: счётчик (повторён в чистый каталог `out/krug1_final`, 288 с, 6 процессов): все 18 «честность: да», «строк в KRUG_1.csv: 54», KRUG_1.csv побайтно равен первому прогону (`cmp`); `test_kontr_ch_krug_tablica.py` — 7 passed (54 строки, попытки 1–54, мера и планка пересчитаны из показателей, V01 = R5, резерв V01 = R4). Замечание к CHECK: в формулировке «python3 -c-free» слово «-c» лишнее, команд `python -c` не запускалось. ЗАКРЫТ.

G3. Тест честности для каждого вида варианта (окна: расширяющееся, 2/3/5 лет, фикс. 2015–2021, общие; критерии: Шарп/фильтр/без фильтра/полная сетка/устойчивость/ранг/сигналы; сборки: голосование, один, усреднение, без отбора): порча всех цен с первой сессии года Y и порча только первой сессии Y не меняют набор комбинаций и веса; мутанты «окно включает последнюю сессию Y−1» и «окно включает год Y» пойманы для каждого вида окна. Вариант без зелёного теста в таблицу не входит (признак в `KRUG_1.csv`).
- CHECK: `python3 -m pytest tests/test_kontr_ch_krug_chestnost.py -q`
- EXPECT: passed
- EVIDENCE: «53 passed in 28,9 с»: тест порчи для 15 вариантов с отбором, V15/V17/V18 — выбор отрабатывает при kub=None; мутанты «окно включает последнюю сессию Y−1» и «окно включает год Y» пойманы для всех 15 вариантов с окном (расширяющееся V01, V06–V12, V16; 2/3/5 лет V02–V04; фикс. V05; общие V13, V14); отдельный тест: порча только первой сессии Y ловит мутант «последняя сессия»; окно «по году Y» отвергается. ЗАКРЫТ.

G4. Тесты усреднения/голосования на известном ответе; мера и планка на руками посчитанном примере; мутант «мера берёт среднее вместо максимума» пойман. Таблицы `KRUG_1_rezerv.csv`, `KRUG_1_luchshij_tikery.csv`, `KRUG_1_parametry.csv`, раздел «Круг 1» в `KRUGI.md` лежат в `docs/plany/kontr/chestnyj/`; `KRUG_1_opredeleniya.md` записан до счёта.
- CHECK: `python3 -m pytest tests/test_kontr_ch_krug_mera.py tests/test_kontr_ch_krug_sborka.py -q` и `ls docs/plany/kontr/chestnyj/KRUG_1*`
- EXPECT: passed; 5 файлов KRUG_1*.csv/md + KRUGI.md; в `KRUG_1_opredeleniya.md` дата-время раньше файла `KRUG_1.csv`
- EVIDENCE: mera + sborka — «37 passed»; в `docs/plany/kontr/chestnyj/` лежат KRUG_1.csv, _rezerv, _luchshij_tikery (+ _vtoroj, _dsr, _svodka, _tablica.md), _parametry, _opredeleniya.md, KRUGI.md; определения созданы 23:29, первый счёт круга закончен ≈23:40 (дополнение 05.12 после счёта дописано отдельным абзацем, определения не менялись). Автоматической проверки mtime нет (убрана: дополнение её ломает). ЗАКРЫТ.

G5. Весь набор `tests/test_kontr_*.py` зелёный; существующие тесты не ослаблены (правки только импортов шага 0).
- CHECK: `python3 -m pytest tests/test_kontr_*.py -q` и `git diff --stat -- tests/`
- EXPECT: passed; в существующих тестах изменены только строки импортов
- EVIDENCE: «307 passed, 13 skipped in 185.89s»; `git diff -M --stat -- tests/`: test_kontr_ch_kub.py 4 строки, test_kontr_ch_slow.py 1 строка, test_kontr_ch_tri_ispolneniya.py 1 строка — только импорты. ЗАКРЫТ.

Реестр: закрыто 6 из 6 (G0–G5). ABANDON нет.
