# GATES K15-24a — варианты круга 24 в JSON (без счёта), 07.12.2026

G1. 12 JSON = карточка
CHECK: python3 -m pytest tests/test_kontr_pr_krug24_karta.py -q -p no:cacheprovider
EXPECT: все тесты зелёные (сверка AB01…AB12 с тремя таблицами карточки и I06, загрузка движком K37)
EVIDENCE: 37 passed in 1.22s

G2. Список, № первой попытки, три ключа
CHECK: тот же тест, test_spisok_i_klyuchi_kartochki_kruga_24
EXPECT: {"karta": 24, "varianty": AB01…AB12, "popytka_nachalo": 825, "opredelenie": "s_dividendami", "shkala": "kalendarnaya", "bez_luchshih_dnej": 3}
EVIDENCE: прошёл в составе 37 passed

G3. Толкования Р272–Р283
CHECK: тот же тест, test_tolkovaniya_zapisany
EXPECT: номера подряд с 272, обязательные темы есть
EVIDENCE: прошёл в составе 37 passed (12 толкований)

G4. Мутанты
CHECK: тот же тест, test_myutanty_kartochek_pojmany (+ test_na_baze_i06_pole_v_pole для AB05–AB07, AB09, AB10, AB12)
EXPECT: каждая подмена даёт ожидаемое расхождение
EVIDENCE: прошли в составе 37 passed (≈75 подмен)

G5. Нет повторов прежних вариантов целиком
CHECK: тот же тест, test_net_povtorov_prezhnih_pravil_celikom, test_heshi_12_razlichny_i_otlichny_ot_prezhnih
EXPECT: совпадений целиком нет
EVIDENCE: прошли в составе 37 passed

G6. Только новые файлы, счёт не запускался, движок не тронут моими правками
CHECK: git status --short moex_volatility/kontr/pravila
EXPECT: без моих правок (изменения K37 — чужие)
EVIDENCE: 8 M и 2 ?? (limit.py, razryv_indeks.py) — все K37, не мои. Счёт не запускался; мои файлы — 12 AB-JSON, KARTOCHKA_24.json, KRUG_24_opredeleniya.md, тест, этот файл.

G7. Все тесты test_kontr_pr_* зелёные
CHECK: python3 -m pytest tests/test_kontr_pr_*.py -q -p no:cacheprovider
EXPECT: зелёные
EVIDENCE: 2876 passed, 13 warnings in 266.28s (красных 0, в том числе тест пакета K32d)
