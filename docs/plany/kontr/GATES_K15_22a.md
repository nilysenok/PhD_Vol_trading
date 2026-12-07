# GATES K15-22a — варианты круга 22 в JSON (без счёта), 07.12.2026

G1. 12 JSON = карточка
CHECK: python3 -m pytest tests/test_kontr_pr_krug22_karta.py -q -p no:cacheprovider
EXPECT: все тесты зелёные (сверка Z01…Z12 с тремя таблицами карточки, загрузка движком)
EVIDENCE: 31 passed in 0.79s

G2. Список, № первой попытки, три ключа
CHECK: тот же тест, test_spisok_i_klyuchi_kartochki_kruga_22
EXPECT: {"karta": 22, "varianty": Z01…Z12, "popytka_nachalo": 777, "opredelenie": "s_dividendami", "shkala": "kalendarnaya", "bez_luchshih_dnej": 3}
EVIDENCE: прошёл в составе 31 passed

G3. Толкования Р251–Р260
CHECK: тот же тест, test_tolkovaniya_zapisany
EXPECT: номера подряд с 251, обязательные темы есть
EVIDENCE: прошёл в составе 31 passed (10 толкований)

G4. Мутанты
CHECK: тот же тест, test_myutanty_kartochek_pojmany
EXPECT: каждая подмена даёт ожидаемое расхождение
EVIDENCE: прошёл в составе 31 passed (≈55 подмен)

G5. Нет повторов прежних вариантов целиком
CHECK: тот же тест, test_net_povtorov_prezhnih_pravil_celikom, test_heshi_12_razlichny_i_otlichny_ot_prezhnih
EXPECT: совпадений целиком нет
EVIDENCE: прошли в составе 31 passed

G6. Только новые файлы, счёт не запускался, движок не тронут моими правками
CHECK: git status --short moex_volatility/kontr/pravila
EXPECT: без моих правок (изменения K35 и ставки — чужие)
EVIDENCE: 11 строк (6 M, 5 ??), все — K35 и ставка (impuls, lozhnyj_proboj, obem_z, variant, signaly и др.), не мои. Счёт не запускался; мои файлы — 12 Z-JSON, KARTOCHKA_22.json, KRUG_22_opredeleniya.md, тест, этот файл.

G7. Все тесты test_kontr_pr_* зелёные
CHECK: python3 -m pytest tests/test_kontr_pr_*.py -q -p no:cacheprovider
EXPECT: зелёные (три красных тестировщика, если не закончил)
EVIDENCE: 2566 passed, 13 warnings (160 с); красных нет, тесты прежних кругов Z-файлами не уронены
