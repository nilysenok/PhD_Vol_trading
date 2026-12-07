# GATES K15-21a — варианты круга 21 в JSON (без счёта), 07.12.2026

G1. 12 JSON = карточка
CHECK: python3 -m pytest tests/test_kontr_pr_krug21_karta.py -q -p no:cacheprovider
EXPECT: все тесты зелёные (сверка Y01…Y12 с таблицей карточки, загрузка движком)
EVIDENCE: 32 passed in 2.30s

G2. Список, № первой попытки, три ключа
CHECK: тот же тест, test_spisok_i_klyuchi_kartochki_kruga_21
EXPECT: {"karta": 21, "varianty": Y01…Y12, "popytka_nachalo": 753, "opredelenie": "s_dividendami", "shkala": "kalendarnaya", "bez_luchshih_dnej": 3}
EVIDENCE: прошёл в составе 32 passed

G3. Толкования Р241–Р250
CHECK: тот же тест, test_tolkovaniya_zapisany
EXPECT: номера подряд с 241, обязательные темы (z, polosa_razryva, obe, 11:50, cel 0,5/0,75/null, 753, K30, bez_luchshih_dnej, X11, T03) есть
EVIDENCE: прошёл в составе 32 passed (Р241–Р250, 10 толкований)

G4. Мутанты
CHECK: тот же тест, test_myutanty_kartochek_pojmany (38 подмен)
EXPECT: каждая даёт ожидаемое расхождение
EVIDENCE: прошёл в составе 32 passed

G5. Нет повторов прежних вариантов целиком
CHECK: тот же тест, test_net_povtorov_prezhnih_pravil_celikom, test_heshi_12_razlichny_i_otlichny_ot_prezhnih, test_s1_sovpadenie_s_prezhnimi
EXPECT: совпадений целиком нет; совпадения одного S1 — перечень в Р245
EVIDENCE: прошли в составе 32 passed. Совпадения S1: Y01–Y06, Y12 — X11; Y11 — T03, U01, U02, U03, U05, X01, X02, X03, X10; Y07–Y10 — нет. S2 нигде раньше не встречался.

G6. Только новые файлы, счёт не запускался, движок не тронут
CHECK: git status --short moex_volatility/kontr/pravila
EXPECT: пусто
EVIDENCE: пусто. Счёт не запускался. Изменённых (не `??`) файлов нет, добавлено 16 новых.

G7. Все тесты test_kontr_pr_* зелёные
CHECK: python3 -m pytest tests/test_kontr_pr_*.py -q -p no:cacheprovider
EXPECT: 2314 + 32 = 2346 passed
EVIDENCE: 2342 passed, 4 failed. НЕ ЗАКРЫТ. Падают (не правились):
 - tests/test_kontr_pr_krug20_karta.py::test_s1_sovpadenie_s_prezhnimi, строка 184: prezhnie_json() исключает только префиксы X/KARTOCHKA; у Y01–Y06, Y12 и Y11 совпадающий S1 попал в перечень (X10/X02/… получили 'Y11', X11 — Y-варианты).
 - tests/test_kontr_pr_k31_svod.py: test_summy_728_44_9 (строка 97: 752 вместо 728), test_spisok_variantov_sovpadaet_s_kartochkami (107), test_semejstva_sovpadayut_s_otcheta_po_44_otkrytym (118: 376 вместо 364). Они читают карточки и CSV по кругу 20 (X, 752 попытки) — падение вызвано кругом 20 (до Y: 376 строк кончаются на X12), не моими файлами.
