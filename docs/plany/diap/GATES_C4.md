# GATES — Ц4: три новых поля варианта (`derzhat_dnej`, `filtr_shirina`, `razmer`), kodir, 06.12.2026

Основание: `docs/plany/diap/zadaniya/C4_novye_polya.md`, раздел 8 контракта (`C_KONTRAKT.md`). G1–G5 — гейты листа; G6–G9 — разложение требований. Прогон 06.12.2026 16:50–17:05 (по `date`).

## G1 — все тесты Ц зелёные, число ≥ 379 + новые
CHECK: cd /Users/nilysenok/Developer/PhD_Vol_trading_gl3v_diap && python3 -m pytest tests/diap -q -k test_c_ -p no:cacheprovider
EXPECT: 0 failed, 0 errors, passed ≥ 379 + 43 (test_c_c4.py)
EVIDENCE: `422 passed, 1088 deselected in 42.63s` (код 0); 379 прежних + 43 новых. Закрыт.

## G2 — таблица мутаций Т4.1–Т4.5: каждая подложена в копии и поймана
CHECK: python3 <каталог сессии>/mut_c4.py (копия scripts/diap, одна замена текста, C_DIAP_SKRIPTY, pytest test_c_c4.py -x; контроль — замена на себя)
EXPECT: все 17 мутаций «упал: да»; контроль — прошёл
EVIDENCE: 17 из 17 «да», контроль `43 passed`; таблица — в `C4_OTCHET.md`. Закрыт.

## G3 — прогон п. 6 на настоящем рынке разработки (H1 и M10, S5 и S6)
CHECK: python3 <каталог сессии>/prog_p6.py (`zagruzit("razrabotka", tf)`, `poschitat` ×3, максимум даты баров, сделки, причины)
EXPECT: максимум даты ≤ 2021-12-30; время H1 ≤ 1 с, M10 ≤ 5 с после прогрева; показателей качества нет
EVIDENCE: бары 2014-06-09 … 2021-12-30 18:00 (H1) и 18:40 (M10); poschitat: H1 S5 0,06 с, S6 0,05 с; M10 S5 0,19 с, S6 0,18 с (первый вызов H1 S5 0,35 с); подробности — `C4_OTCHET.md`. Закрыт.

## G4 — файлы ≤ 500 строк, функции ≤ 60
CHECK: проверка строк и `ast` (end_lineno − lineno + 1) по scripts/diap/c_*.py и test_c_c4.py, test_c_variant.py, test_c_dvizhok.py
EXPECT: макс. файл ≤ 500, макс. функция ≤ 60
EVIDENCE: макс. файл — `c_ispolnenie.py` 358 (test_c_c4.py 363, test_c_dvizhok.py 413); макс. функция скриптов — `_sobrat` 30 (c_ispolnenie), `poschitat` 29; в тестах — `_pozicii` 51 (прежний, не мой). Закрыт.

## G5 — одним процессом в любом порядке
CHECK: python3 -m pytest {dvizhok integr ispolnenie | ispolnenie integr dvizhok | integr dvizhok ispolnenie} -q -p no:cacheprovider; то же с `-p no:randomly`; плюс шесть файлов Ц вперемешку и test_c_c4 перед dvizhok
EXPECT: 0 failed во всех
EVIDENCE: `80 passed` ×3 порядка и `80 passed` с `-p no:randomly`; `195 passed` (c_dvizhok, c_c4, c_ispolnenie, c_integr, c_signaly, c_variant); `92 passed` (c_c4, c_dvizhok). Закрыт.

## G6 — `sys.modules` после `test_poryadok_vybor_dopusk_top_n` равен прежнему; тест-страж падает без правки
CHECK: python3 -m pytest tests/diap/test_c_c4.py -k sys_modules; тот же страж с прежним test_c_dvizhok.py в каталоге сессии
EXPECT: с правкой — passed; без правки — failed (`c_signaly`, `c_ispolnenie` не те, что до теста)
EVIDENCE: с правкой `1 passed`; с прежним файлом `FAILED test_dvizhok_ne_ostavlyaet_podmen_v_sys_modules` (`{'c_signaly': …} != {…}`, `{'c_ispolnenie': …} != {…}`). Закрыт.

## G7 — `c_variant`: три поля, умолчания, отказы; `razmer` запрещён, `filtr_shirina` и `derzhat_dnej` разрешены в `kandidaty`
CHECK: python3 -m pytest tests/diap/test_c_variant.py tests/diap/test_c_c4.py -q -p no:cacheprovider
EXPECT: 0 failed
EVIDENCE: входит в G1 (422 passed); отдельно test_c_variant.py `58 passed`. Закрыт.

## G8 — прежние тесты Ц2 не ослаблены; каждая правка прежнего теста — строкой в отчёте
CHECK: diff с копией до работы (файлы не в git): `test_c_variant.py`, `test_c_dvizhok.py`
EXPECT: ровно две правки: перечень полей `S5_POLNOE` (+1 строка) и `sys.modules` (1 строка)
EVIDENCE: diff — `22d21 > "derzhat_dnej": None, "filtr_shirina": None, "razmer": 1.0,` и `332c332 monkeypatch.setitem(sys.modules, imya, m)` вместо `sys.modules[imya] = m`; обе — в `C4_OTCHET.md`. Закрыт.

## G9 — py_compile чист; файлы Ц1 и Ц3 не изменены
CHECK: python3 -m py_compile scripts/diap/c_*.py tests/diap/test_c_*.py; cmp с копией до работы по c_dannye, c_urovni, c_pokazateli, c_progon, c_reestr, c_vorota, c_otchet, c_otbor; самопроверки `python3 scripts/diap/{c_variant,c_signaly,c_ispolnenie}.py`
EXPECT: компиляция чистая; перечисленные файлы идентичны; самопроверки проходят
EVIDENCE: `compile-ok`; все восемь «не менялся» (`c.py` не открывался и не правился); три самопроверки «пройдена». Закрыт.

## ABANDON
нет

## Реестр
закрыто 9 из 9; ABANDON: 0; pending: 0
