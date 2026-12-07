# GATES K15-20a — варианты круга 20 в JSON (без счёта), 07.12.2026

G1. 12 JSON = карточка
CHECK: python3 -m pytest tests/test_kontr_pr_krug20_karta.py -q -p no:cacheprovider
EXPECT: все тесты зелёные (сверка X01…X12 с таблицей карточки, загрузка движком)
EVIDENCE: 32 passed in 2.08s

G2. Список, № первой попытки, три ключа
CHECK: тот же тест, test_spisok_i_klyuchi_kartochki_kruga_20
EXPECT: {"karta": 20, "varianty": X01…X12, "popytka_nachalo": 729, "opredelenie": "s_dividendami", "shkala": "kalendarnaya", "bez_luchshih_dnej": 3}
EVIDENCE: прошёл в составе 32 passed

G3. Толкования Р229–Р240
CHECK: тот же тест, test_tolkovaniya_zapisany
EXPECT: номера подряд с 229, обязательные темы (z, polosa_razryva, 11:50, cel 0,5, dlinnye, 729, K30, bez_luchshih_dnej, T03) есть
EVIDENCE: прошёл в составе 32 passed

G4. Мутанты
CHECK: тот же тест, test_myutanty_kartochek_pojmany (37 подмен)
EXPECT: каждая даёт ожидаемое расхождение
EVIDENCE: прошёл в составе 32 passed

G5. Нет повторов прежних вариантов целиком
CHECK: тот же тест, test_net_povtorov_prezhnih_pravil_celikom, test_heshi_12_razlichny_i_otlichny_ot_prezhnih, test_s1_sovpadenie_s_prezhnimi
EXPECT: совпадений целиком нет; совпадения одного S1 — перечень в Р237
EVIDENCE: прошли в составе 32 passed. Совпадения S1: X01, X02, X03, X10 — T03, U01, U02, U03, U05; X04, X05 — U04; X06 — T04; X07 — U06; X08 — U07; X09 — T06, U08; X12 — T02; X11 — нет

G6. Только новые файлы, счёт не запускался, движок не тронут
CHECK: git status --short moex_volatility/kontr/pravila
EXPECT: пусто
EVIDENCE: пусто (проверено). Счёт не запускался. `moex_volatility/kontr/out/` в git status — не мой.

G7. Все тесты test_kontr_pr_* зелёные
CHECK: python3 -m pytest tests/test_kontr_pr_*.py -q -p no:cacheprovider
EXPECT: 2275 + 32 = 2307 passed
EVIDENCE: 2306 passed, 1 failed — tests/test_kontr_pr_krug18_karta.py::test_s1_sovpadenie_s_prezhnimi_nazvano_v_kartochke (строка 175): тест круга 18 перебирает весь каталог `varianty/`, исключая только U/KARTOCHKA/R; новые X01…X03, X10, X09 имеют тот же S1 (z, окно 20), и в его перечне совпадений у U01–U03, U05 и U08 появились X-варианты. Не правился (запрет). G7 НЕ ЗАКРЫТ до решения дирижёра (правка исключения "X" в SVOI теста круга 18 — вне моего владения).
