# GATES Ц11т — стыки волны 1, устаревшие тесты, дефект движка (06.12.2026)

## G1 — тесты листов б–д зелёные
CHECK: `python3 -m pytest tests/diap -q -k test_c_`
EXPECT: падают только тесты листов е и ж
EVIDENCE: 14 failed, 880 passed. Падают: `test_c_otchet.py` (5: `test_tablica_izvestnyj_otvet`, `test_bez_otkrytij_pochertki_i_luchshij_po_razrabotke`, `test_luchshij_pravilo_konstanta_pole_karty_ignoriruetsya`, `test_yanvar_malo_dnej`, `test_vtoraya_tablica_v25` — раскладка отчёта, лист е), `test_c_otchet_dop.py` (3, лист е), `test_c_peresch.py` (6, лист ж: `luchshij_c_peresch.py` зовёт `VO._pokaz_okon` без V26 → `KeyError: 'V26'`; нужно `VO.pokaz_vorot(rez, rynok, okna, pokaz)`). Тестов листов б–д и прежних среди упавших нет.

## G2 — мутации пойманы
CHECK: `python3 <scratchpad>/mut.py <scratchpad>` (копии каталога модулей, `C_DIAP_SKRIPTY`)
EXPECT: все ПОЙМАНА
EVIDENCE: ПОЙМАНА ×5: `sila_po` не доходит до второго правила; R3 в 5-м столбце лестницы; поздний выход по времени не проверяется (дефект); запрет входа в день отсечки снят; `sila_po` не читается.

## G3 — хэши описаний реестра
CHECK: `python3 <scratchpad>/g3.py` (хэш `c_variant.hash_opisaniya(opisanie)` каждой строки `cel/reestr.csv` = записанному)
EXPECT: строк 365, расхождений 0
EVIDENCE: строк 365 расхождений 0, код 0

## G4 — сверка дивидендов
CHECK: `python3 scripts/diap/c_dividendy.py --sverka --check`
EXPECT: код 0
EVIDENCE: 172 выплаты загружены, медиана 0,823, в диапазоне 0,884, сдвиги 1,7–4,1 %; код 0

## G5 — дефект ядра: тест падал до правки
CHECK: `python3 -m pytest tests/diap/test_c_c10_styki.py -q` (до правки `c_ispolnenie.py`: упал `test_otlozhennyj_vhod_na_bar_vyhoda…` — позиция 1 до конца ряда)
EXPECT: 10 passed после правки
EVIDENCE: 10 passed

## G6 — числа прежних вариантов (разработка, M10, 3 варианта C9 с `vhod_s`: № 501, 510, 511)
CHECK: `sravni_late.py` на старом (LATE выключен) и новом каталоге модулей
EXPECT: суммы `net` и хэши позиций равны
EVIDENCE: равны у всех трёх: 501 — 6,843167855590709 (b56001e592da), 510 — 6,713661589793687 (c6386206fa87), 511 (выход 10:00) — 4,763768391940102 (1eaef4a053ce)
