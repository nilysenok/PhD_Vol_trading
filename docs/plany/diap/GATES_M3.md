# GATES — M3, круг 2 честного отбора (карточка K2), kodir, 05.12.2026 (начато 02:40 по `date`)

Задание — `zadaniya/M3_krug2.md`; карточки K1/K2 не менять. EVIDENCE — вывод команд, выполненных 05.12 (02:50–03:22 по `date`).

## G1 — вариант 01 = E1; строки реестра кругов 0 и 1 побайтно прежние в прежних столбцах
CHECK: python3 scripts/diap/m_krug.py --sverka-e1; сверка реестра с HEAD (байты HEAD — префикс каждой из 58 строк)
EXPECT: «макс. разность 0.00e+00»; 58 строк реестра из HEAD совпали
EVIDENCE: «E1: 12 показателей совпали, макс. разность 0.00e+00 ≤ 1e-9» (код 0); «строк в HEAD: 58 сейчас: 93 не совпали: []; по кругам {0: 5, 1: 52, 2: 35}; G1 реестр: OK». Ключ входов `55ce99deabfc5cd4` записан в 2 строки варианта 01 (повтор — 0 строк).

## G2 — тесты раздела А: замечание → тест → мутация ловится; `pytest -k test_m_` — passed
CHECK: python3 -m pytest tests/diap -q -k test_m_
EXPECT: passed, 0 failed (перечень «замечание → тест → мутация» — в M3_OTCHET.md)
EVIDENCE: «214 passed, 330 deselected in 6.93s»; перечень — раздел «Замечания кода» в M3_OTCHET.md.

## G3 — смена ставки на копии при посчитанном варианте → отказ с названием изменившегося входа
CHECK: python3 scripts/diap/m_krug.py --kartochka K1 --krug 1 --stavka <копия ставки с изменённой строкой>
EXPECT: отказ (код ≠ 0), в сообщении «stavka» как изменившийся вход; реестр не изменился
EVIDENCE: копия со строкой `2025-12-22,17.00,` вместо `16.00,`: «ОТКАЗ (входы изменились): вариант 01 S5 (a2dd73019c5bf122, круг 1): изменились входы: stavka; пересчёт — только явным ключом --pereschitat …», код 1; md5 реестра до и после `df5b6f58a17399a16c0991b9a8fc3dc9` (совпал).

## G4 — режим валидации: подмена данных с 01.01.2022 не меняет числа; мутация ловится; запись в реестр в режиме — отказ
CHECK: python3 -m pytest tests/diap -q -k "validaciya or rezhim"
EXPECT: passed (в т. ч. тест подмены, мутация «обрезка после статистик», отказ записи в реестр)
EVIDENCE: «11 passed, 533 deselected in 1.64s»; тесты — `test_m_krug2_rezhim.py` (подмена с 01.01.2022, мутация «обрезка после статистик», `ZapisVRezhimeValidacii`).

## G5 — прогон K2: код 0; 35 строк круга 2 (18 + 17); повтор ничего не добавляет
CHECK: python3 scripts/diap/m_krug.py --kartochka K2 --krug 2; затем повтор; подсчёт строк реестра
EXPECT: код 0; krug=2: 35 строк (S5 18, S6 17); повтор — «к счёту 0», реестр не меняется
EVIDENCE: первый прогон: «вариантов 35, к счёту 35 … готово за 396 с»; реестр 93 строки (круг 2 — 35: независимый подсчёт — S5 18, S6 17); повтор: «вариантов 35, к счёту 0 / готово за 2 с», код 0, md5 реестра `b943e605d28759d3b906a79cb660d7e4` до и после.

## G6 — m_validaciya.csv: 87 строк; m_vybor_po_validacii.csv записан
CHECK: python3 scripts/diap/m_krug.py --kartochka K1 --period validaciya; то же K2; чтение таблиц
EXPECT: 87 строк (K1 52 + K2 35); m_vybor_po_validacii.csv есть
EVIDENCE: «строк 87, krug=1: 52, krug=2: 35»; повторы — «к счёту 0»; `tables/m_vybor_po_validacii.csv` записан (S5 № 215, S6 № 201, пара 105,7 %, планка «нет»); реестр не менялся (md5 тот же).

## G7 — независимый пересчёт меры круга 2 из показателей и целей ≤ 1e-6; дат после 30.12.2025 в таблицах 0
CHECK: независимый python (не код движка): мера = max |значение − цель| / |цель| по шести показателям из таблицы; поиск дат ≥ 2026 в таблицах M3
EXPECT: макс. разность ≤ 1e-6; 0 дат
EVIDENCE: «строк в таблице круга 2: 35 (S5 18, S6 17); … макс. разность меры (независимый пересчёт − таблица): 7.813e-07; таблица − реестр: 0.000e+00; по семи таблицам M3 дат после 30.12.2025: 0; G7: OK».

## G8 — a_proverka.py
CHECK: python3 scripts/diap/a_proverka.py
EXPECT: OK
EVIDENCE: последний прогон после всех правок: «OK: pytest tests/diap -k 'not integr' (код 0, 40 с)», итог «OK». (Первый прогон дал красный `test_m_otchet_pravilo::test_real_tablicy_sobirayutsya`: `krug` в `m_vybor_po_validacii.csv` писался как «2.0» — исправлено в `m_vybor.py`.)

## G9 — git status: из моих только файлы владения
CHECK: git status --short -uall
EXPECT: только файлы владения задания M3
EVIDENCE: мои файлы — `scripts/diap/m_blok.py, m_rezhim.py, m_vhody.py, m_tablicy2.py, m_validaciya.py, m_vybor.py` (новые), `m_chtenie.py, m_krug.py, m_krug_tablicy.py, m_otbor.py` (изменены), `tests/diap/test_m_krug2_*.py` (4 новых), `test_m_krug_oborot.py, test_m_yadro_mera.py`, `kartochki/K2_varianty.json`, `reestr_popytok.csv`, `tables/m_krug2_varianty.csv, m_validaciya.csv, m_vybor_po_validacii.csv, m_luchshij_parametry.csv`, `m_krug1_varianty.csv, m_luchshij_po_tikeram.csv, m_pary.csv`, `vyhod/m/` (части и малые файлы), `M3_OTCHET.md`, `GATES_M3.md`. Остальные изменения (`ZHURNAL.md, cikly.md, K2.md, M3_krug2.md, M5_otchet_chestnyj.md, M2_OTCHET.md, m_otchet*, test_m_otchet*, OTCHET_CHESTNYJ.md, GATES_M5.md, rychagi_vladelca.csv`) — не мои. Прежние значения `m_krug1_varianty.csv` побайтно те же (проверено сверкой с HEAD).

## Реестр
закрыто 9 из 9; ABANDON: 0; pending: 0
