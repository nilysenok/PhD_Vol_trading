# GATES — L12b: правки круга 3 в отчёте владельцу OTCHET_A.md, kodir, 04.12.2026

## G1 — отчёт собирается, файл равен пересборке
CHECK: python3 scripts/diap/l9_otchet.py && python3 scripts/diap/l9_otchet.py --check
EXPECT: «записан …OTCHET_A.md», затем «OK», код 0
EVIDENCE: «записан …/OTCHET_A.md», «OK», код 0

## G2 — тесты l9 проходят
CHECK: python3 -m pytest tests/diap -q -k l9
EXPECT: passed, 0 failed
EVIDENCE: 81 passed, 215 deselected in 3.28s

## G3 — цепочка из 7 шагов
CHECK: python3 scripts/diap/a_proverka.py
EXPECT: 7 строк OK, итог OK, код 0
EVIDENCE: 7 строк «OK: …» (l7 ×3, l6 --check, сверка l6/l7, l9 --check, pytest -k 'not integr' 75 с), итог OK, код 0

## G4 — в отчёте нет «nan», «нет данных», «по прошлым данным», «несокругл»
CHECK: grep -c -i -E 'nan|нет данных|по прошлым данным|несокругл' docs/plany/diap/OTCHET_A.md
EXPECT: 0
EVIDENCE: 0

## G5 — подмена флага «в пределах» у «сделок в год S5» и подмена напечатанного меняют тексты (тесты)
CHECK: python3 -m pytest tests/diap/test_l9_pravki.py -q
EXPECT: passed, 0 failed
EVIDENCE: 20 passed (test_flag_v_predelah_menyaet_glavnoe_i_razdel3, test_napechatano_podmena_menyaet_tablicu1_i_razdel3_soglasovanno и др.); мутация «вывод вписан, флаг не читается» в l9_pravki._sdelki — тест флага падает (1 failed), после возврата 20 passed

## G6 — чисел с десятичной точкой вне раздела «Где лежит» нет
CHECK: python3 -c "import re;t=open('docs/plany/diap/OTCHET_A.md',encoding='utf-8').read().split('## 11. Где лежит')[0];print(len(re.findall(r'[0-9]\.[0-9]',t)))"
EXPECT: 0
EVIDENCE: 0

## G7 — строка «Среднее по 17 бумагам» таблицы 3 равна таблице 1 (тест)
CHECK: python3 -m pytest tests/diap/test_l9_pravki.py -q -k srednee
EXPECT: passed, 0 failed
EVIDENCE: 2 passed, 18 deselected (таблицы 3 и 3б против таблиц 1 и 2 и против среднего 17 строк l6_po_tikeram, допуск 0,0051)

## G8 — из моих правок только файлы владения
CHECK: git status --short -uall (мои: scripts/diap/l9_*.py, tests/diap/test_l9_*.py, docs/plany/diap/OTCHET_A.md, docs/plany/diap/GATES_L12b.md)
EXPECT: других моих файлов нет
EVIDENCE: изменены l9_{format,glavnoe,konec,otchet,parametry,razdely_a,razdely_b}.py, test_l9_{glavnoe,otchet}.py, OTCHET_A.md; новые l9_{legenda,pravki,prichiny}.py, test_l9_pravki.py, GATES_L12b.md; остальное в статусе — от L12a и круга 3 (не мои)

## Реестр
закрыто 8 из 8; ABANDON: 0; pending: 0
