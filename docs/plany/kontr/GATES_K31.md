# GATES K31 — пакет I06 и свод по семействам (К-032 п. 2, 3) — 07.12.2026

Владение: `moex_volatility/kontr/pravila/{paket,paket_tablicy,paket_ustoj,svod_semejstv}.py`, `tests/test_kontr_pr_k31_*.py`, выходы `pravila/PAKET_I06.md`, `pravila/PAKET_I06_<раздел>.csv` (12 файлов), `pravila/SVOD_SEMEJSTV.*`, `pravila/SEMEJSTVA_VSEH.csv`. Модули только читают готовые csv и JSON; данных цен нет, `krug` и `vorota` не запускались. Закрыто 8 из 8.

## G1 пакет: семь разделов, каждое число из файла с названным источником
CHECK: `python3 -m pytest tests/test_kontr_pr_k31_paket.py -q -p no:cacheprovider`
EXPECT: все тесты проходят (числа раздела 1 и 2 равны числам исходных csv; семь заголовков разделов в `PAKET_I06.md`)
EVIDENCE: `21 passed` (весь файл; в том числе test_sem_razdelov, test_chisla_razdela_1_ravny_ishodnym_csv, test_chisla_razdela_2_ravny_ishodnym_csv). Над каждой таблицей в `PAKET_I06.md` — период, определение, исполнение, источник-файл. Закрыт.

## G2 январь–февраль 2026 отдельной строкой
CHECK: `grep -n "по нему ничего не выбирается" docs/plany/kontr/pravila/PAKET_I06.md`
EXPECT: одна строка раздела 3 с пометкой
EVIDENCE: `111:` одна строка («`*` Январь–февраль 2026 … по нему ничего не выбирается»); строки `янв–фев 2026*` в обеих таблицах годов, блок с Шарпом года, доходностью и сделками за отрезок, бумагами — под ней. Тест test_yanvar_fevral_2026_otdelnoj_strokoj passed. Закрыт.

## G3 ширина таблиц ≤ 60
CHECK: тесты `test_shirina_tablic_paketa`, `test_shirina_blokov_kontroliruetsya` (paket), `test_shirina_tablic_svoda` (svod); сам сборщик падает на строке > 60
EXPECT: passed
EVIDENCE: `3 passed, 18 deselected` (-k "shirina or pyat or sem" включает ширину; полный прогон 31 passed). Закрыт.

## G4 свод: суммы 728 / 44 / 9
CHECK: `python3 -m pytest tests/test_kontr_pr_k31_svod.py -q -p no:cacheprovider -k "summy or otcheta"`
EXPECT: passed (попыток 728, открыто 44, знак совпал 9 по настоящим файлам)
EVIDENCE: `2 passed, 8 deselected`; в `SVOD_SEMEJSTV.csv` строка «всего»: вариантов 364, попыток 728, выполнили 64, открыто 44, знак 9. Закрыт.

## G5 семейства: совпадение с `SEMEJSTVA_OTCHETA.csv` по 44 открытым
CHECK: `-k otcheta` (тест test_semejstva_sovpadayut_s_otcheta_po_44_otkrytym)
EXPECT: passed
EVIDENCE: passed вместе с G4 (`2 passed`): правило по полям JSON даёт совпадение на всех 44 без подбора. Закрыт.

## G6 тесты: синтетика с известным ответом, мутанты, настоящие файлы
CHECK: `python3 -m pytest tests/test_kontr_pr_k31_*.py -q -p no:cacheprovider`
EXPECT: все проходят; мутанты падают на подложенной ошибке
EVIDENCE: `31 passed in 0.92s`. Мутанты (внутри `pytest.raises(AssertionError)`, т. е. тест известного ответа на них падает): лучший по S1 вместо min; попытки = число вариантов; «мало сделок» не учитывается; (γ₄ − 1)/4 вместе с SR²/2; знак γ₃; без бумаги делит на 16. Закрыт.

## G7 повторный запуск даёт те же файлы побайтно
CHECK: sha256 всех 17 выходов после первого и второго запуска обоих модулей (`cmp`) и тест `test_povtor_pobajtno` (оба модуля)
EXPECT: хэши равны
EVIDENCE: `cmp h1 h2` без различий, `POVTOR_OK 17` (17 файлов по маске: мои 16 — PAKET_I06.md, 12 csv, SVOD_SEMEJSTV.md/.csv, SEMEJSTVA_VSEH.csv — и чужой PAKET_I06_pravila.md); оба теста test_povtor_pobajtno passed. Закрыт.

## G8 только файлы владения
CHECK: `git status --short`
EXPECT: мои новые файлы только из списка владения; прочее — не мои
EVIDENCE: мои новые: 4 модуля, 2 файла тестов, `PAKET_I06.md`, 12 `PAKET_I06_*.csv`, `SVOD_SEMEJSTV.{md,csv}`, `SEMEJSTVA_VSEH.csv`, `GATES_K31.md`. Остальное в `git status` (`krug.py`, `vorota.py`, `razryv_otkr.py`, `bez_luchshih.py`, `tests/*k30*`, `GATES_K30/P1`, `PAKET_I06_pravila.md`, `DVIZHOK.md`, `GATES_K032`, `ZHURNAL`, `K-032_blok`, задания) — другого агента или дирижёра. `SEMEJSTVA_OTCHETA.csv`, `otchet*.py`, существующие тесты не тронуты (`git diff` пуст; test_kontr_pr_k26_otchet `7 passed`). Закрыт.
