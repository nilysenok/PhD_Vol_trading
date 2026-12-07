# GATES Ц21а — раздел «Пояснения» и подпись соседа портфеля

G1 раздел «Пояснения» после легенды, до таблицы владельца, строки ≤ 60, нет файла — раздела нет
CHECK: python3 -m pytest tests/diap/test_c_c14_poyasneniya.py -q
EXPECT: 8 passed
EVIDENCE: 8 passed in 1.31s

G2 мутации ловятся (перенос до 61 знака; раздел после таблицы; подпись по первому участнику)
CHECK: каждая подложена в рабочий файл/копию, прогон теста G1, затем возвращена
EXPECT: тест падает на каждой
EVIDENCE: перенос 61 — 2 failed; раздел после таблицы — 2 failed; подпись по первому — 5 failed; после возврата 8 passed

G3 прежние тесты `test_c_`
CHECK: python3 -m pytest tests/diap -q -k test_c_
EXPECT: 0 failed
EVIDENCE: до правки подписи в формат «все→…» — 3 failed (ширина 61 в c14_paket 1205/1401 — устранена сокращением до «все→30 мин раньше»);
  остался 1 failed: test_c_c13_paket.py::test_sosedi_1304_kuda_i_prefiks_podpis_do_60_znakov (ждёт «0,4→0,3», «0,4→0,5» —
  прежнее поведение, которое задание называет ошибкой; файл вне владения Ц21а — передано дирижёру). ABANDON: G3 — до правки теста.

G4 `c.py --otchet`, `luchshij_c.py --luchshij` на настоящих файлах
CHECK: python3 scripts/diap/c.py --otchet; python3 scripts/diap/luchshij_c.py --luchshij
EXPECT: код 0
EVIDENCE: --luchshij код 0; --otchet код 2 — «последняя строка реестра не с текущим sha_koda (пересчёт --run не сделан)»: ожидаемо после правки c_*.py; ABANDON до повторов карточек дирижёром

G5 длина строк cel/otchet.md
CHECK: python3 -c "print(max(len(s) for s in open('docs/plany/diap/cel/otchet.md',encoding='utf-8').read().split('\n')))"
EXPECT: ≤ 60
EVIDENCE: 60 (файл не пересобран — отказ G4)
