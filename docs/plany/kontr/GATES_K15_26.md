# GATES K15-26 — варианты круга 26 в JSON (без счёта), 07.12.2026

G1. 12 JSON = карточка
CHECK: python3 -m pytest tests/test_kontr_pr_krug26_karta.py -q -p no:cacheprovider
EXPECT: все тесты зелёные (сверка AD01…AD12 с тремя таблицами карточки и файлом AC01, загрузка движком K39)
EVIDENCE: 40 passed in 0.89s

G2. Список, № первой попытки, три ключа
CHECK: тот же тест, test_spisok_i_klyuchi_kartochki_kruga_26
EXPECT: {"karta": 26, "varianty": AD01…AD12, "popytka_nachalo": 873, "opredelenie": "s_dividendami", "shkala": "kalendarnaya", "bez_luchshih_dnej": 3}
EVIDENCE: прошёл в составе 40 passed

G3. Толкования Р295…
CHECK: тот же тест, test_tolkovaniya_zapisany
EXPECT: номера подряд с 295, обязательные темы есть
EVIDENCE: прошёл в составе 40 passed (10 толкований, Р295–Р304)

G4. AD05–AD08 отличаются от AC01 только названным; S1 AD01–AD04 тождественна S1 AC01
CHECK: тот же тест, test_ad_otlichayutsya_ot_ac01_tolko_nazvannym, test_s1_ad01_ad04_tozhdestvenna_ac01
EXPECT: зелёные
EVIDENCE: прошли в составе 40 passed

G5. Мутанты и хэши
CHECK: тот же тест, test_myutanty_kartochek_pojmany, test_heshi_12_razlichny_i_otlichny_ot_prezhnih, test_net_povtorov_prezhnih_pravil_celikom
EXPECT: каждая подмена даёт ожидаемое расхождение; 12 различных хэшей, не равных прежним
EVIDENCE: прошли в составе 40 passed (≈70 подмен)

G6. Загрузчик движка читает все 12 файлов (без счёта)
CHECK: python3 -c "variant.zagruzit(...)" для AD01…AD12 (+ variant.hesh)
EXPECT: без ошибок
EVIDENCE: AD01…AD12 ok, 12 различных хэшей (AD01 37791a85…, AD05 65b0ab82…, AD09 53768b55…, AD12 c5cdff72…). Ни одна запись карточки не оказалась недопустимой (ves 3,4·5 = 17 допустимо).

G7. Владение: только мои файлы, счёт не запускался, движок не тронут
CHECK: git status --short
EXPECT: мои новые файлы — 12 AD-JSON, KARTOCHKA_26.json, KRUG_26_opredeleniya.md, тест, этот файл (остальное — K40b, чужое)
EVIDENCE: так и есть; M-файлы и test_kontr_pr_k40_b.py, GATES_K40b.md — лист K40b. Счёт не запускался, out/pravila/vorota/ не читался.

G8. Прежние тесты не падают от новых файлов
CHECK: python3 -m pytest tests/test_kontr_pr_*.py -q -p no:cacheprovider --deselect tests/test_kontr_pr_k40_b.py
EXPECT: зелёные
EVIDENCE: 3140 passed, 6 deselected (новый тест K40b, чужой, ещё писался), 13 warnings in 227.74s
