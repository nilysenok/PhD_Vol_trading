# GATES — Ц0, контракт внутридневного движка S5/S6, arhitektor, 06.12.2026

Задание: `docs/plany/diap/zadaniya/C0_kontrakt.md`. Владение: `docs/plany/diap/C_KONTRAKT.md`, этот файл. Кода нет.
Каждая команда — из корня копии (`cd /Users/nilysenok/Developer/PhD_Vol_trading_gl3v_diap &&`).
Гейты записаны до контракта (16:00); EVIDENCE — вывод прогона 06.12.2026 16:08 на итоговом файле. Текст CHECK и EXPECT после записи не менялся.

## G1 — файл контракта есть, не длиннее 350 строк
CHECK: test -f docs/plany/diap/C_KONTRAKT.md && test "$(wc -l < docs/plany/diap/C_KONTRAKT.md)" -le 350 && wc -l < docs/plany/diap/C_KONTRAKT.md
EXPECT: число ≤ 350, код возврата 0
EVIDENCE: `281`, код возврата 0

## G2 — шесть формул показателей со ссылками файл:строка на код печати; каждая ссылка указывает на существующую строку
CHECK: python3 в памяти — в разделе «4. Показатели» найти шесть строк таблицы формул (sharpe_ew, dohodnost_pct, prosadka_pct, dolya_pribylnyh_dnej_pct, ekspoziciya_pct, sdelok_vhodov_v_god), в каждой — хотя бы одна ссылка вида `(l2_yadro|l2_vesa|l6_raschet|m_yadro|a_obshchee|l2_metriki).py:N`; для всех ссылок файла проверить, что `scripts/diap/<файл>` имеет строку N
EXPECT: `formul 6 iz 6; ssylok K, bityh 0`
EVIDENCE: `formul 6 iz 6; ssylok 25, bityh 0`. Сверх команды (вручную, чтением кода): каждая ссылка указывает на строку с названной формулой — `l2_yadro.py` 57-64 (чистая доходность), 67-81 (ставка, total, excess), 93-95 и 108 (Шарп), 120-132 (пять показателей бумаги), `l6_raschet.py` 62-64 (средние по 17 и знак просадки), `l2_metriki.py` 107-108, `l2_vesa.py` 45-51 и `a_obshchee.py` 73-98 (равные веса, пропуск = 0), `m_yadro.py` 60-91 и 94-106.

## G3 — три списка владения (Ц1, Ц2, Ц3) не пересекаются; ни один путь не попадает под запрет `_obshchee_C.md`
CHECK: python3 в памяти — собрать пути из подразделов «Владение Ц1/Ц2/Ц3», посчитать попарные пересечения и пути, совпадающие с `scripts/diap/l*.py`, `scripts/diap/m_*.py`, `tests/diap/test_l*`, `tests/diap/test_m_*`, существующими файлами копии
EXPECT: `C1 n1, C2 n2, C3 n3; peresechenij 0; zapretnyh 0; sushchestvuyushchih 0`
EVIDENCE: `C1 6, C2 10, C3 15; peresechenij 0; zapretnyh 0; sushchestvuyushchih 0`

## G4 — у каждой функции стыка есть сигнатура и формат возврата
CHECK: python3 в памяти — строки таблицы «Стыки» (раздел 2): в каждой непустые столбцы «сигнатура» (есть скобки) и «возврат»; число строк
EXPECT: `stykov N, bez signatury 0, bez vozvrata 0`, N ≥ 12
EVIDENCE: `stykov 24, bez signatury 0, bez vozvrata 0`

## G5 — список тестов и мутаций по каждому листу
CHECK: python3 в памяти — в разделе 5 посчитать пункты `Т1.`, `Т2.`, `Т3.` и пометки мутаций `М:` по листам; обязательные из задания названы (исполнение на баре сигнала; порча после T; комиссия на границе; уровень из данных того же дня; открытие без пропуска; даты после 03.02.2026; проверка вне ворот)
EXPECT: тестов у каждого листа ≥ 6, мутаций у каждого листа ≥ 4, обязательных 7 из 7
EVIDENCE: `C1: testov 12, s mutaciej 11; C2: testov 12, s mutaciej 11; C3: testov 10, s mutaciej 6 ; obyazatelnyh 7 iz 7`

## G6 — ворота и правила счёта записаны так, как в блоке владельца
CHECK: grep -c по контракту: `03.02.2026`, `30.12.2021`, `пропуск`, `по цене открытия следующего бара`, `0,05 %`, `sharpe_ew_252`, `365,25`
EXPECT: каждая строка встречается ≥ 1 раза
EVIDENCE: `03.02.2026: 8; 30.12.2021: 7; пропуск: 11; по цене открытия следующего бара: 1; 0,05 %: 1; sharpe_ew_252: 6; 365,25: 1` (счёт вхождений в памяти python3, не `grep -c`: считает вхождения, а не строки)

## G7 — вне владения ничего не изменено
CHECK: git status --short | grep -v -E "docs/plany/diap/(C_KONTRAKT|GATES_C0)\.md" | grep -E "C_KONTRAKT|scripts/diap/c|tests/diap/test_c|docs/plany/diap/cel" ; git status --short docs/plany/diap/C_KONTRAKT.md docs/plany/diap/GATES_C0.md
EXPECT: две строки `??` — только два файла владения; файлов `c_*.py`, `test_c_*`, `cel/` нет
EVIDENCE: первая часть — пусто (у `grep` код 1: совпадений нет, это и ожидалось); вторая — `?? docs/plany/diap/C_KONTRAKT.md`, `?? docs/plany/diap/GATES_C0.md`, код возврата 0. Остальные строки `git status` (журнал, листы заданий, файлы соседних листов Ц0а и Ц0и) — не мои.

## ABANDON (только с причиной; гейт не удалять и не переписывать)
нет

## Реестр
закрыто 7 из 7; ABANDON: 0; pending: 0
