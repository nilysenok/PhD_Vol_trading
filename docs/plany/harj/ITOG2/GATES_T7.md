# GATES — тестировщик Т7, блок 12: находки проверяющих П4 и П5 (тесты; код `models_v2/` не меняется), 07.12.2026

Тесты: новый файл `tests/test_gl3v_harj_blok12_nahodki.py` + замена двух тавтологий в `tests/test_gl3v_harj_okno2_dm.py` (строка 101) и `tests/test_gl3v_harj_pril_centr.py` (строка 73). Ослаблять нельзя; красный тест, выявивший недоделку автора, остаётся красным. Команды G1–G9 запускались с тремя файлами и `-k`.

## G1 — тавтология `assert MT.based` заменена проверкой области подмены (`check_based_scope`); подложенные ошибки (подмена не действует; подмена не снимается) ловятся
CHECK: python3 -m pytest -q tests/test_gl3v_harj_okno2_dm.py tests/test_gl3v_harj_pril_centr.py tests/test_gl3v_harj_blok12_nahodki.py -k "based or holm_group"
EXPECT: passed; мутанты убиты
EVIDENCE: 2 passed, 26 deselected (test_based_scope_mutants_are_caught: nullcontext и «подмена не снимается» убиты `killed_assert`)

## G2 — тавтология `isinstance(pd.__version__, str)` заменена `check_base_name` (правило = NEW_BASE = `pr_src.BASE` = id «баз.»); подложенная ошибка (другой id) ловится
CHECK: python3 -m pytest -q tests/test_gl3v_harj_okno2_dm.py tests/test_gl3v_harj_pril_centr.py tests/test_gl3v_harj_blok12_nahodki.py -k "rule_still or base_name"
EXPECT: passed; мутант убит
EVIDENCE: 2 passed, 26 deselected

## G3 — `pr_spravka.check()` не меняет шесть рядов `*.bez_isklyucheniya.parquet`: mtime_ns и sha256 прежние (и `SCHET_SPRAVKA.json`)
CHECK: python3 -m pytest -q tests/test_gl3v_harj_okno2_dm.py tests/test_gl3v_harj_pril_centr.py tests/test_gl3v_harj_blok12_nahodki.py -k "check_does_not_touch"
EXPECT: passed
EVIDENCE: 1 passed, 27 deselected. Подложенная ошибка — прежний `pr_spravka.py` из `git show HEAD:` на копии каталога: «CAUGHT: время изменения K14…full_h1.bez_isklyucheniya.parquet другое»

## G4 — `check()` возвращает ошибку при испорченном числе / `пары` / sha в копии `SCHET_SPRAVKA.json` и при испорченном или отсутствующем файле ряда; мутант «check пишет ряды» убит
CHECK: python3 -m pytest -q tests/test_gl3v_harj_okno2_dm.py tests/test_gl3v_harj_pril_centr.py tests/test_gl3v_harj_blok12_nahodki.py -k "check_reports or check_writing"
EXPECT: passed
EVIDENCE: 6 passed, 22 deselected

## G5 — `ITOG.md` и `P_g_filtr.md`: правило фильтра — степень 0,625, показатель 1,6, обе границы; «F = mu²» не правило базовой (в P_g — только помеченная цитата правила `sqrt`); мутанты текста убиты
CHECK: python3 -m pytest -q tests/test_gl3v_harj_okno2_dm.py tests/test_gl3v_harj_pril_centr.py tests/test_gl3v_harj_blok12_nahodki.py -k "filter"
EXPECT: passed
EVIDENCE: 2 passed, 26 deselected

## G6 — `ITOG.md` и `P_b_bumagi.md` не называют таблицу по 17 бумагам «Таблица 3.1»; мутанты убиты
CHECK: python3 -m pytest -q tests/test_gl3v_harj_okno2_dm.py tests/test_gl3v_harj_pril_centr.py tests/test_gl3v_harj_blok12_nahodki.py -k "table31"
EXPECT: passed
EVIDENCE: 1 passed, 27 deselected

## G7 — `P_z_irao.md`: названное наименьшим (и наибольшим) изменение действительно такое по неокруглённым числам `SCHET_SPRAVKA.json`; в данных есть пара, равная после округления (h5 full и h22 full — +2,5)
CHECK: python3 -m pytest -q tests/test_gl3v_harj_okno2_dm.py tests/test_gl3v_harj_pril_centr.py tests/test_gl3v_harj_blok12_nahodki.py -k "irao"
EXPECT: passed
EVIDENCE: 1 passed, 27 deselected

## G8 — `P_zh_otbor.md`: круги с наименьшим зазором названы все по данным `pr_zh.stamps()` (`REESTR.csv` + первый коммит карточки); мутанты «круг 14», «круги 15, 16» убиты
CHECK: python3 -m pytest -q tests/test_gl3v_harj_okno2_dm.py tests/test_gl3v_harj_pril_centr.py tests/test_gl3v_harj_blok12_nahodki.py -k "gap"
EXPECT: passed
EVIDENCE: 1 passed, 27 deselected

## G9 — `OKNO2.md` («Вывод», раздел 10) и `P_a_okna.md`: фраза «расширяющееся окно точнее базовой за 2017–2025 на …» есть, проценты равны `OKNO2_M17.csv` (8,6 / 5,2 / 7,2) и строке таблицы П.а.1
CHECK: python3 -m pytest -q tests/test_gl3v_harj_okno2_dm.py tests/test_gl3v_harj_pril_centr.py tests/test_gl3v_harj_blok12_nahodki.py -k "expanding"
EXPECT: passed
EVIDENCE: 1 passed, 27 deselected

## G10 — три файла зелёные; новый файл ≤ 60 с
CHECK: python3 -m pytest -q tests/test_gl3v_harj_blok12_nahodki.py tests/test_gl3v_harj_okno2_dm.py tests/test_gl3v_harj_pril_centr.py
EXPECT: all passed; новый файл ≤ 60 с
EVIDENCE: 28 passed in 21.12s (новый файл отдельно: 15 passed in 6.42s)

## Реестр
закрыто 10 из 10; ABANDON: 0; pending: 0
