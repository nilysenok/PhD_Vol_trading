# GATES K63 — `razryv_otkr.stop` совместно с `ili`, `porog_storon`, `zapret_korotkih`, `zapas_do_celi`, `ves.posle`; JSON стоп-вариантов круга 52 (09.12.2026)

Задание: `docs/plany/kontr/zadaniya/K63_stop_sovmestimost.md`. Гейты записаны до работы; EVIDENCE — после прогона.

G1. Причины запретов названы по коду
CHECK: раздел «Дополнение K63» в `DVIZHOK.md`
EXPECT: для `ili`, `porog_storon`/`zapret_korotkih`, `zapas_do_celi`, `ves.posle` — причина (содержательная или «не определено в карточке»)
EVIDENCE: записано: `ili.proverit` (K46), `storony.proverit` (K48) — перечни «не определено в карточке того круга»; `zapas_do_celi`, `ves.posle` — общий список `obshchee_k53.CUZHIE`; содержательных причин нет — ЗАКРЫТ

G2. Загрузчик принимает AR01 со `stop` 1,0 и 2,0 (S1 и S2)
CHECK: python3 -m pytest tests/test_kontr_pr_k63_stop.py -q -p no:cacheprovider
EXPECT: зелёные
EVIDENCE: 36 passed (test_zagruzchik_prinimaet_stop_s_polyami_ar01) — ЗАКРЫТ

G3. Сделки основной ветви и ветви `ili` (с `porog_storon`, `zapret_korotkih`, `zapas_do_celi`, `ves.posle`) выходят по стопу на ожидаемом баре по ожидаемой цене; мутанты падают
CHECK: тот же прогон
EXPECT: зелёные
EVIDENCE: те же 36 passed (test_ili_stop_obe_vetvi ×8, test_porog_storon_zapret_korotkih_zapas_stop ×8, test_s2_… ×4, test_ves_posle_stop ×2, test_v_bare_vhoda… ×8, test_mutant_lovitsya ×3: стоп с бара входа, уровень от цены входа, знак короткой) — ЗАКРЫТ

G4. `stop: null` — результат побайтно прежний, хэши прежних вариантов не меняются
CHECK: тот же прогон + tests/test_kontr_pr_k36_hesh.py (в общем прогоне G6)
EXPECT: зелёные
EVIDENCE: test_stop_null_pobajtno_prezhnij прошёл; k36_hesh прошёл — ЗАКРЫТ

G5. Регресс кругов 1–51 двумя половинами
CHECK: sh docs/plany/kontr/instrumenty/regress.sh 1 26 <каталог>; … 27 51 <каталог>
EXPECT: «plohih priznak: 0»
EVIDENCE: «sravneno fajlov: 206; plohih priznak: 0» и «sravneno fajlov: 258; plohih priznak: 0» — ЗАКРЫТ

G6. Тесты по заданию: tests/test_kontr_pr_k63*.py tests/test_kontr_pr_krug5*.py tests/test_kontr_pr_k36*.py tests/test_kontr_pr_k4*.py
EXPECT: зелёные
EVIDENCE: 1514 passed, 4 failed — КРАСНОЕ: test_kontr_pr_k46_hesh.py::test_oshibki_ili[kw1], test_kontr_pr_k48_hesh.py::test_nesovmestimye_polya_oshibka_zagruzki[nesov1-pole0…2] утверждают прежний запрет `stop` (по заданию прежние тесты не правятся; решение — владельцу). Вне списка: ещё 4 в test_kontr_pr_k55_oshibki.py (2), test_kontr_pr_k56_oshibki.py (2) по той же причине — НЕ ЗАКРЫТ

G7. Часть 2: BD01, BD02, BD05–BD08, `KARTOCHKA_52.json` (12), Р492 снят, тест карты 12, `GATES_K15_52.md`; пробный счёт BD01 во временный каталог
CHECK: python3 -m pytest tests/test_kontr_pr_krug52_karta.py -q -p no:cacheprovider
EXPECT: зелёные; число сделок и выходов по стопу BD01 названо
EVIDENCE: 33 passed; BD01: сделок S1 78 / 68, S2 73 / 63 (e = 0 / 1), выходов по стопу S1 7 / 6, S2 6 / 5 — ЗАКРЫТ

G8. Владение; счёт круга 52 не запускался; данные ≥ 2022 и `vorota/` не читались; файлы ≤ 500 строк
CHECK: git status --short; wc -l
EXPECT: только файлы из владения
EVIDENCE: изменены `ili.py`, `storony.py`, `obshchee_k53.py` (тесты прежних кругов не правились), DVIZHOK, Р492, `KARTOCHKA_52.json`, тест карты, GATES_K15_52; новые BD01, BD02, BD05–BD08, тест K63, этот файл; `krug --karta 52` не запускался (только временная 9052) — ЗАКРЫТ

Реестр: закрыто 7 из 8; G6 — красные прежние тесты (запрет, снятый заданием), передача.
