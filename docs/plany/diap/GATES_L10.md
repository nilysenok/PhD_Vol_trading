# GATES — L10 правки круга 2: таблицы и код l6/l7 (подход A), kodir, 04.12.2026

Задание: `docs/plany/diap/zadaniya/L10_pravki_krug2_tablicy.md`. Команды — из корня копии `PhD_Vol_trading_gl3v_diap`.

## G1 — l7: позиции прежние, --bez-rascheta, --sverka, --check
CHECK: python3 scripts/diap/l7_otbory.py --vyhod docs/plany/diap/vyhod/l7 --bez-rascheta; затем --bez-rascheta --sverka; затем --bez-rascheta --check; shasum -a 256 vyhod/l7/pozicii_A_varianty.parquet parametry_A_varianty.csv
EXPECT: коды 0; последние строки OK; SHA-256 47797723…, 9518967d…
EVIDENCE: обычный запуск rc=0 («позиции: 147840 строк»); --sverka: «строк V0 36960, эталон 36960, только с одной стороны 0, max |Δ позиции| 0.0, max |Δ доходности| 0.0», OK; --check: OK (коды 0 — a_proverka.py шаги 1–2: «OK … код 0»); shasum: 47797723c79b3fb3…, 9518967d04f53cde… (прежние); manifest.json — изменён только раздел ocenka (хэши a_obshchee, l7_ocenka, l7_otbory).

## G2 — l6: построение и --check
CHECK: python3 scripts/diap/l6_a_tablicy.py; python3 scripts/diap/l6_a_tablicy.py --check
EXPECT: код 0; последняя строка OK
EVIDENCE: построение: 9 таблиц (svod 26, opredeleniya 18, po_tikeram 68, parametry 170, po_godam 10, spravochnye 120, stavka 16, fig41_sverka 10, vhody 12 строк); --check: «параметры: V0 = L4 на 2022–2025: 136 из 136; ключей V0 за 2026: 34» / OK; a_proverka.py: «OK: l6 --check (код 0, 4 с)»

## G3 — шесть показателей П1 прежние до 4-го знака
CHECK: чтение tables/l6_svod.csv (period=P1, 6 показателей S5 и S6); v_predelah_5pct
EXPECT: S5 1,2794; 1,8438; 1,0660; 0,7414; −1,8653; 57,8067; S6 2,0571; 3,7054; 3,0860; 1,9724; −4,6641; 61,3842; вне ±5 % только «сделок в год» S5
EVIDENCE: S5 [1.2794, 1.8438, 1.066, 0.7414, -1.8653, 57.8067]; S6 [2.0571, 3.7054, 3.086, 1.9724, -4.6641, 61.3842]; вне ±5 %: [['S5', 'sdelok_v_god']]

## G4 — pytest l6/l7/obshchee/proverka
CHECK: python3 -m pytest tests/diap -q -k "l6 or l7 or obshchee or proverka"
EXPECT: passed, 0 failed
EVIDENCE: «142 passed, 62 deselected, 2 errors». КРАСНОЕ: 2 errors — тесты test_l9_otchet.py (test_tablica1_i_2_raven_l6_svod, test_tablica3_znacheniya_iz_l6_po_tikeram: попали в выборку из-за «l6» в имени); причина: l9_razdely_b.py:40 ждёт метку схемы `ravnye_vesa_stage5`, теперь `ravnye_vesa_W1_EW` (метка stage5 для W1_EW была бы ложной, Д7). l9 не в моём владении. Без test_l9_otchet: `-k "(l6 or l7 or obshchee or proverka) and not l9_otchet"` → 142 passed. Весь tests/diap без integr и без test_l9_otchet: 188 passed.

## G5 — мутация кода оценки: --sverka + --check не OK
CHECK: python3 -m pytest tests/diap -q -k "sverka_ne_pishet"; он же на прежней логике записи (временно возвращена в l7_otbory.py, затем восстановлена)
EXPECT: passed; на прежней логике — failed
EVIDENCE: на новом коде «1 passed»; с возвращённой прежней логикой записи: «3 failed, 1 passed» (test_l7_klyuchi_proverki_ne_pishut…[--sverka], […--proverka-svoda], test_l7_sverka_ne_pishet_i_oshibka_ocenki_vidna_v_check); логика восстановлена, l7_otbory.py 200 строк

## G6 — нет nan в параметрах
CHECK: grep -c nan docs/plany/diap/tables/l6_parametry.csv docs/plany/diap/tables/l6_po_tikeram.csv
EXPECT: 0 в обоих
EVIDENCE: l6_parametry.csv:0, l6_po_tikeram.csv:0 (было 0 и 34); тест на настоящей строке V0 2026, S5 и S6: test_l6_parametry_hvosta_2026_nastoyashchaya_stroka_V0[S5|S6] passed

## G7 — a_proverka.py
CHECK: python3 scripts/diap/a_proverka.py
EXPECT: все шаги, кроме l9 --check, OK
EVIDENCE: OK: l7 --sverka (код 0, 3 с); OK: l7 --check (код 0, 4 с); OK: l6 --check (код 0, 4 с); НЕ OK: l9 --check (код 2: «строк 0 по условию … ravnye_vesa_stage5») — ожидаемо; НЕ OK: pytest tests/diap -k 'not integr' (код 1: «1 failed, 194 passed, 10 errors» — все 11 в test_l9_otchet.py по той же причине, что G4). Итог «НЕ OK: l9 --check, pytest …», код 1. Весь pytest без test_l9_otchet — 188 passed. Шаг pytest красный из-за l9, не из-за l6/l7.

## G8 — git status: только файлы владения
CHECK: git status --short -uall
EXPECT: только файлы владения L10
EVIDENCE: изменены: scripts/diap/{a_obshchee,l6_a_tablicy,l6_param,l6_raschet,l6_sverka,l6_tabl,l6_vhod,l7_ocenka,l7_otbory}.py; новые {a_proverka,l6_prichiny,l6_stavka}.py; tests/diap/{test_l6_godam,test_l7_manifest,test_l7_ocenka}.py, новые test_a_proverka, test_l6_ravnye, test_l6_stavka; tables/l6_*, l7_*, новый l6_stavka.csv; vyhod/l7/manifest.json (ocenka); L6_OTCHET.md, L7_OTCHET.md, GATES_L10.md. Прочее untracked (krugi/k2_*, zadaniya/L10_*, vyhod/ishodnye, vyhod/povtor) — до меня.

## ABANDON (только с причиной)
ABANDON: G4-l9 два теста test_l9_otchet (и шаг pytest в G7) не могут быть зелёными до правки l9_razdely_b.py:40 (не мой файл, следующий лист).

## Реестр
закрыто 6 из 8 (G1, G2, G3, G5, G6, G8); G4 и G7 — частично (красное только в test_l9_otchet и l9 --check); ABANDON: 1; pending: 0
