# GATES — L12a правки круга 3: код и таблицы l6/l7, команда проверки, kodir, 04.12.2026

## G1 — таблицы пересобраны, позиции l7 прежние, оба --check OK
CHECK: python3 scripts/diap/l7_otbory.py --vyhod docs/plany/diap/vyhod/l7 --bez-rascheta; python3 scripts/diap/l6_a_tablicy.py; затем --check обоих; shasum -a 256 vyhod/l7/pozicii_A_varianty.parquet parametry_A_varianty.csv
EXPECT: коды 0; --check -> OK; хэши 47797723…, 9518967d… (как до правок)
EVIDENCE: коды 0 и 0; `l7_otbory.py … --bez-rascheta --check` -> OK; `l6_a_tablicy.py --check` -> OK; shasum 47797723c79b…, 9518967d04f5… (прежние). l7_*.csv и l6_svod/opredeleniya/parametry/fig41 побайтно те же (cmp). В манифесте изменились только kod_ocenki_sha256 для a_obshchee.py и l7_stavka.py.

## G2 — шесть показателей П1 в l6_svod.csv прежние
CHECK: python3 (чтение l6_svod.csv, period P1, vosproizvedeno)
EXPECT: S5 1,2794; 1,8438; 1,0660; 0,7414; −1,8653; 57,8067. S6 2,0571; 3,7054; 3,0860; 1,9724; −4,6641; 61,3842
EVIDENCE: S5 [1.2794, 1.8438, 1.066, 0.7414, -1.8653, 57.8067]; S6 [2.0571, 3.7054, 3.086, 1.9724, -4.6641, 61.3842] — совпало.

## G3 — напечатанных констант в коде l6 нет
CHECK: grep -n "1\.28\|57\.8\|61\.4" scripts/diap/l6_*.py
EXPECT: пусто
EVIDENCE: пусто (0 строк; код grep 1). Плюс test_napechatano_v_kode_l6_net_vpisannyh_chisel (passed).

## G4 — тесты
CHECK: python3 -m pytest tests/diap -q -k "l6 or l7 or obshchee or proverka or napechat"
EXPECT: passed, 0 failed
EVIDENCE: 185 passed, 1 failed (90 deselected). Красный один: tests/diap/test_l9_otchet.py::test_tablica3_i_3b_znacheniya_iz_l6_po_tikeram (код l9 подставляет pometka вместо числа Шарпа у бумаг с 1–9 днями; l9 правит следующий лист — допустимо по заданию). Весь `-k "not integr"`: 274 passed, 1 failed (тот же).

## G5 — a_proverka: зависший шаг и отсутствующий шаг дают НЕ OK
CHECK: pytest tests/diap/test_a_proverka.py (реальный зависший процесс sleep 30 при лимите 0,5 с; тест без l9_otchet.py)
EXPECT: passed; НЕ OK, код 1
EVIDENCE: 17 passed. test_proverka_zavisshij_shag_ne_ok_po_vremeni_nastoyashchij_process: «НЕ OK: завис (превышено время: больше 0.5 с…», итог «НЕ OK: завис», код 1, следующий шаг идёт; test_proverka_net_l9_otchet_ne_propusk_a_ne_ok: «НЕ OK: l9 --check (нет файла scripts/diap/l9_otchet.py…», код 1.

## G6 — выходные 2025 в l6_po_godam.csv и справочных строках
CHECK: python3 (dat_v_vyhodnye 2025 > 0; сумма по годам = строка dat_v_vyhodnye P2 в l6_spravochnye.csv)
EXPECT: 2025 > 0; суммы равны
EVIDENCE: S5 и S6: 2025 = 65; сумма по годам 74 = строка P2 (74.0). Годы: 2022 0, 2023 0, 2024 3, 2025 65, 2026 6; П1 = 68.

## G7 — git status: только файлы владения
CHECK: git status --short -uall
EXPECT: из моих — только файлы владения
EVIDENCE: изменены: scripts/diap/{a_obshchee,a_proverka,l6_a_tablicy,l6_raschet,l6_stavka,l6_sverka,l6_tabl,l6_vhod,l7_stavka}.py, новый l6_dop.py; tests/diap/{test_a_proverka,test_l6_godam}.py, новые test_a_napechatano.py, test_l6_dop.py; tables/l6_{po_godam,po_tikeram,spravochnye,stavka,vhody}.csv; vyhod/l7/manifest.json; L6_OTCHET.md, L7_OTCHET.md; napechatano_A.csv; GATES_L12a.md. Прочие untracked (krugi/k3_*, vyhod/ishodnye, vyhod/povtor, zadaniya/L12a_*) — не мои.

## G8 — тесты: единый источник напечатанного (файл = l2_metriki = слова владельца Д-006), мутация 61,4 -> 61,3 ловится
CHECK: pytest tests/diap/test_a_napechatano.py; мутация файла 61,4 -> 61,3 (на время) и повтор
EXPECT: passed; мутированный файл даёт расхождения
EVIDENCE: 8 passed; с мутацией 61.3 в napechatano_A.csv — 3 failed (test_napechatano_sovpadaet_so_slovami_vladeltsa_d006, …_chislo_znakov_i_znak_minus_lovyatsya, …_konstanty_l2_metriki_ravny_faylu); файл возвращён (61.4), 8 passed.

## G9 — хвост 2026: 05.01.2026 и 27 дат в l6_stavka.csv; ключевая ставка по датам; малые бумаги; бумага без позиций; вход в последний день
CHECK: python3 (чтение таблиц l6_*.csv)
EXPECT: последняя строка l6_stavka: 2026-01-05, 27; столбцы klyuchevaya_stavka_*; pometka «меньше 10 дней…»; строки spravochnye с tip vhodov_v_poslednij_den, chislo_dat_perioda и др.
EVIDENCE: l6_stavka последняя строка 2026-01-05..2026-02-03, 27, ряд равен ключевой «да»; отрезок 2024-10-28..2025-12-30 — «нет», до 5.00 п. п.; 14 отрезков до 25.10.2024 — «нет источника в ветке». po_tikeram: 19 строк с «меньше 10 дней…». spravochnye 148 строк (120 + 28); vhodov_v_poslednij_den: P2 S6 = 1 (TATN), остальные 0; 5 строк «бумага без позиций…» (chislo = Шарп строки, --check OK).

## G10 — a_proverka.py: шаг сверки таблиц l6/l7 и шаг l7 --proverka-svoda
CHECK: python3 scripts/diap/a_proverka.py --sverka-tablic (без пересборки); полный python3 scripts/diap/a_proverka.py
EXPECT: OK; 7 шагов
EVIDENCE: --sverka-tablic: 8 сравнений (2 периода × 2 стратегии × равные веса/схема печати), расхождений 0, «OK». Полный прогон: OK: l7 --sverka, l7 --check, l7 --proverka-svoda, l6 --check, сверка таблиц; НЕ OK: l9 --check (ожидаемо: дата хвоста в тексте «Главного»), НЕ OK: pytest (один тест l9, см. G4).

## Реестр
закрыто 10 из 10; ABANDON: 0; pending: 0. Красное, оставленное следующему листу (l9): `l9 --check` и test_l9_otchet::test_tablica3_i_3b_znacheniya_iz_l6_po_tikeram.
