# GATES K15-23a — варианты круга 23 в JSON (без счёта), 07.12.2026

G1. 12 JSON = карточка
CHECK: python3 -m pytest tests/test_kontr_pr_krug23_karta.py -q -p no:cacheprovider
EXPECT: все тесты зелёные (сверка AA01…AA12 с тремя таблицами карточки и I06, загрузка движком K36)
EVIDENCE: 34 passed in 0.93s

G2. Список, № первой попытки, три ключа
CHECK: тот же тест, test_spisok_i_klyuchi_kartochki_kruga_23
EXPECT: {"karta": 23, "varianty": AA01…AA12, "popytka_nachalo": 801, "opredelenie": "s_dividendami", "shkala": "kalendarnaya", "bez_luchshih_dnej": 3}
EVIDENCE: прошёл в составе 34 passed

G3. Толкования Р261–Р271
CHECK: тот же тест, test_tolkovaniya_zapisany
EXPECT: номера подряд с 261, обязательные темы есть
EVIDENCE: прошёл в составе 34 passed (11 толкований)

G4. Мутанты
CHECK: тот же тест, test_myutanty_kartochek_pojmany (+ test_na_baze_i06_pole_v_pole для AA08/AA11/AA12)
EXPECT: каждая подмена даёт ожидаемое расхождение
EVIDENCE: прошли в составе 34 passed (≈70 подмен)

G5. Нет повторов прежних вариантов целиком
CHECK: тот же тест, test_net_povtorov_prezhnih_pravil_celikom, test_heshi_12_razlichny_i_otlichny_ot_prezhnih
EXPECT: совпадений целиком нет
EVIDENCE: прошли в составе 34 passed

G6. Только новые файлы, счёт не запускался, движок не тронут моими правками
CHECK: git status --short moex_volatility/kontr/pravila
EXPECT: без моих правок (изменения K36 и K32b — чужие)
EVIDENCE: 7 M и 5 ?? — все K36/K32b (razryv_otkr, signaly, variant, ibs, shirota, variant_proverki, paket*), не мои. Счёт не запускался; мои файлы — 12 AA-JSON, KARTOCHKA_23.json, KRUG_23_opredeleniya.md, тест, этот файл.

G7. Все тесты test_kontr_pr_* зелёные
CHECK: python3 -m pytest tests/test_kontr_pr_*.py -q -p no:cacheprovider
EXPECT: зелёные
EVIDENCE: 2 failed, 2727 passed (до правки толкований; затем мой тест — зелёный, 34 passed). Красный остаётся один: tests/test_kontr_pr_k14_karta.py:169 (test_spisok_kartochki_kruga_1) — `VAR.glob("A*.json")` захватывает AA*.json; не правил (чужой тест круга 1). ОТКРЫТО: нужен фикс glob (напр. `A[0-9][0-9].json`) владельцем теста.
