# GATES — Ц18в (порядок кандидатов `--poryadok god_min`), kodir, 07.12.2026

Отступление: файл заведён после кода (гейты до работы не писались); EVIDENCE — выводы команд, выполненных 07.12 после правки.

## G1 — порядок по убыванию sh_god_min оригинала, `--maks 1` берёт разных
CHECK: python3 -m pytest tests/diap/test_c_c13_poryadok.py -q -k "poryadok_god_min or dvojnik_ishchetsya or ravenstvo or pravilo_korrelyacii"
EXPECT: 4 passed
EVIDENCE: прогон всего файла — 15 passed (0,9 с); порядок god_min [12, 14, 11] против меры [11, 12, 14]; maks 1 — № 12 против № 11.

## G2 — три отказа (код 2): нет --dopusk, нет столбца sh_god_min, пусто/не число у кандидата пула; иное значение — отказ argparse
CHECK: python3 -m pytest tests/diap/test_c_c13_poryadok.py -q -k "otkaza or pustoe_znachenie_ne"
EXPECT: 2 passed
EVIDENCE: 15 passed в файле (см. G1).

## G3 — без параметра текст побайтно прежний
CHECK: python3 -m pytest tests/diap/test_c_c13_poryadok.py tests/diap/test_c_dvojniki.py tests/diap/test_c_c11_dopusk.py -q
EXPECT: 0 failed
EVIDENCE: 68 passed (8,7 с); тест `pechat_vtoraya_stroka…` сверяет текст с параметром, очищенный от строки и столбца, с текстом без параметра.

## G4 — N разработки растёт на строки prosmotry_c13_<S>.csv, открытия — в N проверки
CHECK: python3 -m pytest tests/diap/test_c_c13_poryadok.py -q -k "n_razrabotki or n_nastoyashchih or otkrytie"
EXPECT: 3 passed
EVIDENCE: 15 passed в файле; настоящие файлы: 568 и 1 088 строк, `RE.chitat_prosmotry` их учитывает.

## G5 — мутации пойманы (5 из 5)
CHECK: python3 -m pytest tests/diap/test_c_c13_poryadok.py -q -k mutaciya
EXPECT: 5 passed
EVIDENCE: порядок по мере → `proverit_poryadok`; по возрастанию → он же; god_min двойника по его хэшу → он же; пустое в конец без отказа → `test_tri_otkaza_kod_2`; N без c13 → `proverit_n_razrabotki`. Все пойманы (15 passed).

## G6 — интеграционный гейт листа
CHECK: python3 -m pytest tests/diap -q -k test_c_
EXPECT: 0 failed
EVIDENCE: 1439 passed, 1088 deselected (110 с).

## Реестр
закрыто 6 из 6; ABANDON: 0; pending: 0
