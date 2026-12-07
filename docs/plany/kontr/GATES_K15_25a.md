# GATES K15-25a — варианты круга 25 в JSON (без счёта), 07.12.2026

G1. 12 JSON = карточка
CHECK: python3 -m pytest tests/test_kontr_pr_krug25_karta.py -q -p no:cacheprovider
EXPECT: все тесты зелёные (сверка AC01…AC12 с тремя таблицами карточки, I06 и X11, загрузка движком K38)
EVIDENCE: 39 passed in 0.94s

G2. Список, № первой попытки, три ключа
CHECK: тот же тест, test_spisok_i_klyuchi_kartochki_kruga_25
EXPECT: {"karta": 25, "varianty": AC01…AC12, "popytka_nachalo": 849, "opredelenie": "s_dividendami", "shkala": "kalendarnaya", "bez_luchshih_dnej": 3}
EVIDENCE: прошёл в составе 39 passed

G3. Толкования Р284–Р294
CHECK: тот же тест, test_tolkovaniya_zapisany
EXPECT: номера подряд с 284, обязательные темы есть
EVIDENCE: прошёл в составе 39 passed (11 толкований)

G4. Мутанты
CHECK: тот же тест, test_myutanty_kartochek_pojmany (+ test_na_baze_pole_v_pole для AC09–AC12, test_chasovye_kak_i06_krome_tf_vhoda_max_bar)
EXPECT: каждая подмена даёт ожидаемое расхождение
EVIDENCE: прошли в составе 39 passed (≈85 подмен)

G5. Нет повторов прежних вариантов целиком
CHECK: тот же тест, test_net_povtorov_prezhnih_pravil_celikom, test_heshi_12_razlichny_i_otlichny_ot_prezhnih
EXPECT: совпадений целиком нет
EVIDENCE: прошли в составе 39 passed

G6. Только новые файлы, счёт не запускался, движок не тронут моими правками
CHECK: git status --short moex_volatility/kontr/pravila
EXPECT: без моих правок (изменения K38 — чужие)
EVIDENCE: 6 M и 1 ?? (oborot.py) — все K38, не мои. Счёт не запускался; мои файлы — 12 AC-JSON, KARTOCHKA_25.json, KRUG_25_opredeleniya.md, тест, этот файл.

G7. Все тесты test_kontr_pr_* зелёные
CHECK: python3 -m pytest tests/test_kontr_pr_*.py -q -p no:cacheprovider
EXPECT: зелёные
EVIDENCE: 3020 passed, 13 warnings in 219.68s (красных 0; тест K25 T11 к этому моменту уже зелёный)

G8. Загрузчик движка читает все 12 файлов
CHECK: python3 -c "variant.zagruzit(...)" для AC01…AC12 (+ variant.hesh)
EXPECT: без ошибок
EVIDENCE: AC01…AC12 ok, 12 различных хэшей (19a415b25d, b06550ef8f, 430f5716ff, b6e476fb8a, 0c41c6b8b3, 781dc73ee3, 5b1480e688, 40894b7172, cc2844287c, f099a455d9, af4d2edf60, b4c19e8688). Ни одна запись карточки не оказалась недопустимой (otn_10 + maks_signalov и otn_10 + polosa_razryva — допустимы по K38).
