# GATES — M6b: правки отчёта владельцу по замечаниям круга 2, kodir, 05.12.2026

Файл составлен до начала работы (05:01 по `date`); EVIDENCE заполнен по факту запуска (перед сдачей).

## G1 — сборка и самопроверка
CHECK: python3 scripts/diap/m_otchet.py; echo код=$?; python3 scripts/diap/m_otchet.py --check; echo код=$?
EXPECT: «записан …OTCHET_CHESTNYJ.md», код=0; «OK», код=0
EVIDENCE: «записан …/docs/plany/diap/OTCHET_CHESTNYJ.md», код=0; «OK», код=0 (826 строк)

## G2 — перечень «замечание → правка → тест» по 12 пунктам задания
CHECK: grep -c "^| [0-9]* |" docs/plany/diap/M6b_OTCHET.md
EXPECT: 12 строк перечня, у каждой — имя теста, который есть в `tests/diap/test_m_otchet*.py`
EVIDENCE: 12; все имена `test_*` из файла найдены в `tests/diap/test_m_otchet*.py` (цикл grep "def <имя>" — без пропусков)

## G3 — тесты сборщика и пять мутаций
CHECK: python3 -m pytest tests/diap -q -k test_m_otchet
EXPECT: passed, 0 failed; среди них тесты-мутации: мера пары вместо стратегии; склейка конфигураций; попытки с нечестными строками; расхождение с кодом 0; подмена строки таблицы — каждая ловится
EVIDENCE: «84 passed, 558 deselected»; мутации — `test_p1_mutaciya_mera_pary_…`, `test_parametry_po_datam_ne_skleivayut_…`, `test_p3_mutaciya_nechestnye_stroki_…`, `test_p11_mutaciya_rashozhdenie_s_kodom_0_…`, `test_p11_podmena_stroki_tablicy_na_cel_otkaz`

## G4 — раздел 7 не больше трети отчёта; внутренних имён полей нет
CHECK: awk-подсчёт строк раздела 7 и всего отчёта; grep -c -E "vybor_ex|_rm_type|consec_entry|ansambl|kriterij|sostav|okno =" по тексту отчёта до раздела 11
EXPECT: строк раздела 7 ≤ трети строк отчёта; grep → 0
EVIDENCE: раздел 7 — 56 строк из 826 (6,8 %); grep по всему отчёту — одно вхождение, имя файла `tables/m_sdelki_ansambl.csv` в списке сумм раздела 11 («как пересобрать»); до раздела 11 — 0

## G5 — сверка 12 случайных чисел отчёта с таблицами
CHECK: python3 (файл в папке сессии) — 12 чисел из отчёта против `tables/*.csv` и реестра
EXPECT: 12 из 12 совпали
EVIDENCE: «совпало 12 из 12» (Шарп по годам, мера второго периода, доходность хвоста, 5-й перцентиль бутстрапа, мера вариантов круга 2 — округление от 6 знаков); реестр: 92 строки, честных строк S5 44 + 1 круга 0 = 45, S6 43 + 1 = 44 — как в отчёте

## G6 — в рабочей копии из моих только файлы владения
CHECK: git status --short -uall
EXPECT: мои изменения — только `scripts/diap/m_otchet*.py`, `tests/diap/test_m_otchet*.py`, `docs/plany/diap/{OTCHET_CHESTNYJ.md,rychagi_vladelca.csv,razvedka_do_testa.csv,M6b_OTCHET.md,GATES_M6b.md}`
EVIDENCE: мои: `m_otchet.py`, `m_otchet_{chtenie,format,glavnoe,krugi,luchshie,param,pravilo,razbor}.py` (изменены), `m_otchet_{slova,stolbcy,vyvody}.py` (новые), `test_m_otchet{,_pomoshch,_pravilo}.py` (изменены), `test_m_otchet_{m6b,stolbcy}.py` (новые), `OTCHET_CHESTNYJ.md`, `razvedka_do_testa.csv`, `M6b_OTCHET.md`, `GATES_M6b.md`; прочие изменённые файлы (`m_krug*.py`, `m_otbor.py`, `m_validaciya.py`, `m_vybor.py`, `m_vhody.py`, `m_tablicy2.py`, `ZHURNAL.md`, `cikly.md`, `K3*`, `M7_OTCHET.md`, `GATES_M6a/M7.md`) — других кодеров, мной не трогались

## Реестр
закрыто 6 из 6; ABANDON: 0; pending: 0
