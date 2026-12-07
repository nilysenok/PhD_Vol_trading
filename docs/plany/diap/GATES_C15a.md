# GATES Ц15а — правки отчёта и `c_stress --check` по оценке круга 11 (07.12.2026)

Владение: `scripts/diap/c_reestr.py` (не менялся), `c_stress.py`, `c_otchet.py`, `c_otchet_dop.py`, `c_otchet_tab.py`, `tests/diap/test_c_c11_otchet.py`.
Мутации — в копиях каталога кода вне репозитория (`scratchpad/c15a_m1…m5/scripts/diap`, запуск с `C_DIAP_SKRIPTY`).

G1 Счёт просмотров: «всего» = S5 + S6, файл `prosmotry_proverki.csv` не входит
CHECK: python3 -m pytest tests/diap/test_c_c11_otchet.py -q -k vsego_prosmotrov
EXPECT: 1 passed; мутация m1 (`sum(prosmotry.values())`) — тест падает
EVIDENCE: passed; m1 — failed (`всего 5` нет в отчёте, получено 12)

G2 `c_stress --check`: пропуск только трёх столбцов 5 % и только когда их нет
CHECK: python3 -m pytest tests/diap/test_c_c11_otchet.py -q -k check_
EXPECT: 2 passed; мутация m2 (убрана строка «в файле нет столбца») — оба теста падают
EVIDENCE: passed; m2 — 2 failed (в том числе мутация аналитика: скрыт `dopushchen_d9` и перевёрнуто решение → код 0 вместо 1)

G3 Таблица открытий после круга 8 с числами
CHECK: python3 -m pytest tests/diap/test_c_c11_otchet.py -q -k tablica_otkrytij
EXPECT: 1 passed; мутация m3 (Шарп разработки взят из строки проверки) — падает
EVIDENCE: passed; m3 — failed

G4 Легенда и размер позиции
CHECK: python3 -m pytest tests/diap/test_c_c11_otchet.py -q -k "legenda or razmer"
EXPECT: 2 passed; мутация m5 (столбцы размера в обратном порядке) — падает
EVIDENCE: passed; m5 — failed

G5 Одно определение DSR: `c_otchet.dsr_okna(okno, reestr, vorota, s, stroka, dannye, pokaz, dop=0, n=None) -> (DSR, N)`
CHECK: python3 -m pytest tests/diap/test_c_c11_otchet.py -q -k dsr
EXPECT: 2 passed; мутация m4 (просмотры устойчивости не входят в N) — падает
EVIDENCE: passed; m4 — 2 failed; число в `otchet.md` не меняется: прежние тесты DSR (`test_c_otchet`, `test_c_otchet_dop`) зелёные без правок утверждений

G6 Весь набор, строки ≤ 60
CHECK: python3 -m pytest tests/diap -q -k test_c_
EXPECT: 0 failed
EVIDENCE: 1198 passed, 1088 deselected, 0 failed; отчёт настоящих файлов собран в памяти (sha_koda подменён), 157 строк, самая длинная — 60 знаков

Отступления: (1) легенда круга 11 — отдельной добавкой `legenda_c11()` после прежних 8 строк, а не внутри `legenda()`: прежний тест `test_c_c10_otchet` держит `len(legenda()) ≤ 8`; (2) `c.py --otchet` на настоящих файлах отказывает кодом 2 (`sha_koda` открытий 9–16 не текущий — повтор карточек дирижёром впереди).

Прежние тесты, утверждение которых изменено раскладкой (было → стало):
- `test_c_otchet_dop.test_prosmotry_proverki_i_pometka_posle_prosmotra`: список «открытие 9 S5, открытие 10 S5» → заголовок таблицы, строки открытий 9 и 10, подпись.
- `test_c_otchet.test_shirina_stolbcov_16_i_11`: заголовок таблицы на строке 8 + 2 → 8 + 4 + 2 (четыре строки добавки легенды).
