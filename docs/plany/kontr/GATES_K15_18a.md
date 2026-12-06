# GATES K15-18a — варианты круга 18 в JSON (без счёта), 07.12.2026

G1. 10 JSON = карточка
CHECK: python3 -m pytest tests/test_kontr_pr_krug18_karta.py -q -p no:cacheprovider
EXPECT: все тесты зелёные (сверка U01…U10 с таблицей карточки, загрузка движком)
EVIDENCE: 28 passed in 1.71s

G2. Список, № первой попытки, два ключа
CHECK: тот же тест, test_spisok_i_klyuchi_kartochki_kruga_18
EXPECT: {"karta": 18, "varianty": U01…U10, "popytka_nachalo": 701, "opredelenie": "s_dividendami", "shkala": "kalendarnaya"}
EVIDENCE: прошёл в составе 28 passed

G3. Толкования Р207–Р217
CHECK: тот же тест, test_tolkovaniya_zapisany
EXPECT: номера подряд с 207, обязательные темы (z, polosa, 10:40, 11:50, 701, T03) есть
EVIDENCE: прошёл в составе 28 passed

G4. Мутанты
CHECK: тот же тест, test_myutanty_kartochek_pojmany (34 подмены)
EXPECT: каждая даёт ожидаемое расхождение
EVIDENCE: прошёл в составе 28 passed

G5. Нет повторов прежних вариантов целиком
CHECK: тот же тест, test_net_povtorov_prezhnih_pravil_celikom, test_heshi_10_razlichny_i_otlichny_ot_prezhnih, test_s1_sovpadenie_s_prezhnimi_nazvano_v_kartochke
EXPECT: совпадений целиком нет; совпадения одного S1: U01, U02, U03, U05 — T03 (названо в карточке), U08 — T06 (не названо)
EVIDENCE: прошли в составе 28 passed

G6. Только новые файлы, счёт не запускался, движок не тронут
CHECK: git status --short moex_volatility/kontr/pravila
EXPECT: пусто
EVIDENCE: пусто (проверено). Счёт не запускался. `moex_volatility/kontr/out/` в git status — не мой, не создавал.
