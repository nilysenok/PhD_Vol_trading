# GATES — M8a, круг 4 честного отбора и замечания кода круга 3, kodir, 05.12.2026

Выводы команд — в файлах сессии (scratchpad) и в тексте ниже; цифры перемерены 05.12.2026 10:2x–10:4x по часам Мака.

## G1 — сверка E1 и прежние строки реестра
CHECK: python3 scripts/diap/m_krug.py --kartochka K1 --krug 1 --sverka-e1; git diff --numstat docs/plany/diap/reestr_popytok.csv; сравнение значений 115 прежних строк с `git show HEAD:…`
EXPECT: код 0; прежние строки побайтно прежние
EVIDENCE: «E1: 12 показателей совпали, макс. разность 0.00e+00 ≤ 1e-9», код 0. `git diff --numstat`: 11 добавлено, 0 удалено (прежние 115 строк — префикс файла); различий значений в 115 строках — 0 (все столбцы, включая ключ входов). Ключ входов прежних строк не менялся (подтверждение пересчётом — в `vyhod/m/pereschet_klyuchej.csv`, 225 строк, «НЕ СОВПАЛО: 0»). — закрыт

## G2 — раздел А: 8 замечаний → тесты → мутации ловятся; повтор K1, K2, K3 → «к счёту 0»
CHECK: python3 -m pytest tests/diap -q -m integr; m_krug.py --kartochka K1 --krug 1, K2 --krug 2, K3 --krug 3
EXPECT: passed; «к счёту 0» по трём кругам
EVIDENCE: `61 passed, 813 deselected in 265.01s` (25 прежних мутаций + 36 новых М8а; без подложенной ошибки названные тесты проходят, с ошибкой — падают); K1 «вариантов 52, к счёту 0», K2 «вариантов 35, к счёту 0», K3 «вариантов 23, к счёту 0», реестр и печать не изменились. Таблица «замечание → тест → мутация» — в `M8a_OTCHET.md`. — закрыт

## G3 — sharpe_obratnye_vol
CHECK: tests/diap/test_m_krug4_krug0.py::test_m_krug4_b_kontrol_chestnyj_sejchas_0_205_ravno_l7_svod; столбец в таблицах кругов и валидации
EXPECT: 0,205; столбец у всех строк S5
EVIDENCE: «честный сейчас» V1 L7 S5 при обратных вол. весах = 0,205 (`round(znach,3) == 0.205` и равно `tables/l7_svod.csv`, 1e-6); `sharpe_obratnye_vol` и `sharpe_obratnye_vol_2018_2021` — у всех 57 строк S5 кругов 1–4 (круг 1 — 26 из 26, круг 2 — 18, круг 3 — 13, круг 4 — S5 нет), у S6 пусто; в `m_validaciya.csv` столбец у 57 строк S5 из 121, у S6 пусто; прежние столбцы побайтно прежние (проверено сравнением с HEAD). — закрыт

## G4 — сверка валидации K4 с карточкой (401, 405, 406, 407, 408, 410, 411)
CHECK: python3 scripts/diap/m_krug.py --kartochka K4 --krug 4 --period validaciya
EXPECT: Шарп до 0,005, экспозиция до 0,01 п. п., входы точно
EVIDENCE: 401 0,5246/0,367 %/33; 405 0,1899/0,268 %/27; 406 0,1726/0,116 %/14; 407 0,2453/0,052 %/8; 408 0,1611/0,064 %/6; 410 0,2372/0,122 %/13; 411 0,1148/0,186 %/20 — все семь в допуске карточки (проверено скриптом: Шарп ≤ 0,005, экспозиция ≤ 0,01, входы равны). Расхождений нет. 402, 403, 404, 409 — в карточке «не считалось»; на 2018–2021: 0,0245/47, 0,2142/35, 0,0986/31, −0,3951/43. `m_validaciya.csv` — 121 строка. — закрыт

## G5 — круг 4
CHECK: python3 scripts/diap/m_krug.py --kartochka K4 --krug 4 --processy 4; повтор
EXPECT: код 0; 11 строк круга 4; повтор «к счёту 0», строк не прибавил
EVIDENCE: первый прогон — 11 вариантов посчитаны (5 мин 11 с), реестр 115 → 126; таблицы круга упали на `m_pary` (`KeyError: 'S5'`: в круге 4 нет S5) — исправлено в `m_krug_tablicy.stroka_pary` (Д-013: недостающая стратегия берётся из прошлых кругов; тест `test_m_krug4_pary_krug_tolko_s6…` + 2 мутации); повтор «вариантов 11, к счёту 0», реестр 126 строк, печать 126 строк (`m_pechat.py` → OK). — закрыт

## G6 — m_proverka
CHECK: python3 scripts/diap/m_proverka.py; порчи на копиях (scratchpad/neg_check.py, neg_kartochka.py)
EXPECT: все шаги OK (шаги «устойчивость», «отчёт» — только по чужим таблицам); порчи → НЕ OK
EVIDENCE: 12 шагов (E1, реестр, прежние байты, карточки, реестр из частей, пересборка таблиц, мера, ключи, подтверждения, даты, круг 0 (долгий, 146 с), M1 таблицы (1 с), M1 пересчёт (265 с), pytest integr (280 с)) — OK; НЕ OK три: «устойчивость M7» (таблицы M7 описывают прежнюю пару S6 № 315 — чужие, их пересобирает лист M7/m_ustojch), «отчёт --check» (отчёт и приложение — чужой лист), «pytest быстрые» (1 падение: `test_m_itog.py::test_real_dliny_i_yazyk` — файл чужого листа, длина ITOG 353 строки при пределе 350; 481 passed). Всего 746 с. Порчи на копии → НЕ OK: изменённая строка реестра, удалённая, переставленная пара, дописанная мимо записи; дописанная руками строка подтверждений, изменённый хэш показателей, изменённый хэш позиций; обмен номеров 401↔402 в карточке, изменённое описание 405, лишняя карточка K5. Без порчи — OK. — закрыт (с названными НЕ OK по чужим файлам)

## G7 — pytest
CHECK: python3 -m pytest tests/diap -q -k "test_m_ and not integr"; -m integr
EXPECT: passed; быстрый прогон — секунды
EVIDENCE: быстрый: `1 failed, 481 passed, 392 deselected in 44.81s` (единственное падение — `test_m_itog.py::test_real_dliny_i_yazyk`, чужой файл, см. G6); время 45 с, а не секунды: 482 теста, самый долгий — 2,9 с, остальное — загрузка. Интеграционный (мутации): `61 passed in 265 с`. — закрыт (время быстрого прогона — 45 с, не «секунды»)

## G8 — a_proverka
CHECK: python3 scripts/diap/a_proverka.py
EXPECT: OK
EVIDENCE: все шаги l6/l7/l9 и `m_proverka --bez-pytest` (15 с) — OK; `НЕ OK: pytest tests/diap -k 'not integr'` — единственное падение `test_m_itog.py::test_real_dliny_i_yazyk` (810 passed, 1 failed), чужой файл. — НЕ закрыт целиком: зелёного `OK` нет из-за чужого теста длины ITOG

## G9 — git status
CHECK: git status --short -uall
EXPECT: из моих — только файлы владения
EVIDENCE: изменены: `scripts/diap/{a_proverka,m_klyuchi,m_krug,m_krug_tablicy,m_pereschet,m_perestroit,m_proverka,m_reestr,m_tablicy2,m_validaciya}.py`; новые: `m_obratnye_vol,m_pechat,m_proverka_dop,m_proverka_m1,m_vosstanov`; тесты: `test_m_krug2_oblochka, test_m_krug3_zamechaniya, test_m_krug_oborot, test_m_mutacii_integr` (правки), `test_m_krug4_{povtor,proverka,krug0}` (новые); данные: `reestr_popytok.csv` (+11), `reestr_pechat.csv`, `kartochki/K4_varianty.json`, `tables/m_krug{1,2,3}_varianty.csv` (+2 столбца справа), `m_krug4_varianty.csv`, `m_pary.csv`, `m_validaciya.csv`, `m_vybor_po_validacii.csv`, `vyhod/m/krug4`, `vyhod/m/validaciya/krug4`, `vyhod/m/pereschet_klyuchej.csv`. Остальное изменённое (`m_otchet*`, `m_itog*`, `m_ustojch*`, `OTCHET_CHESTNYJ*`, `M7_OTCHET`, `razvedka_do_testa`, `rychagi_vladelca`, `tables/m_ustojch_*`) — чужих листов. — закрыт

## Реестр
закрыто 8 из 9 (G1–G7, G9); G8 не закрыт: `a_proverka` красный из-за одного чужого теста; ABANDON: 0
