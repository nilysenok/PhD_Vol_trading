# GATES K15-27 — варианты круга 27 в JSON (без счёта), 07.12.2026

G1. 12 JSON = карточка
CHECK: python3 -m pytest tests/test_kontr_pr_krug27_karta.py -q -p no:cacheprovider
EXPECT: все тесты зелёные (AE01…AE12 против таблиц KARTOCHKA_27.md, AC01, I06, загрузчик K41)
EVIDENCE: 44 passed (после правки ожидания служебных полей; первый прогон — 4 failed из-за /ogovorka)

G2. Список и ключи KARTOCHKA_27.json (897, s_dividendami, kalendarnaya, 3)
CHECK: тест test_spisok_i_klyuchi_kartochki_kruga_27
EXPECT: зелёный
EVIDENCE: прошёл в составе 44 passed

G3. Толкования Р305… записаны
CHECK: тест test_tolkovaniya_zapisany
EXPECT: зелёный
EVIDENCE: прошёл (Р305–Р314)

G4. S1 AE01–AE08 = S1 AC01; AE09–AE12 отличаются от I06 только maks_pozicij, ves и служебными полями
CHECK: тесты test_s1_*, test_ae09_ae12_*
EXPECT: зелёные
EVIDENCE: прошли

G5. Мутанты и хэши
CHECK: test_myutanty_kartochek_pojmany, test_heshi_12_razlichny
EXPECT: зелёные
EVIDENCE: прошли (≈60 подмен; 12 различных хэшей, не равных прежним)

G6. Загрузчик движка читает все 12 (без счёта)
CHECK: variant.zagruzit + variant.hesh для AE01…AE12
EXPECT: без ошибок
EVIDENCE: ok; AE01 6e71adea, AE05 da7450c3, AE09 2aaab681, AE12 6a61272a

G7. Владение, счёт не запускался
CHECK: git status --short
EXPECT: новые файлы только из списка владения
EVIDENCE: 12 AE-JSON, KARTOCHKA_27.json, KRUG_27_opredeleniya.md, тест, этот файл (moex_volatility/kontr/out/ — не мой, прежний)

G8. Прежние тесты карточек не падают от новых файлов
CHECK: python3 -m pytest tests/test_kontr_pr_krug*_karta.py -q -p no:cacheprovider
EXPECT: зелёные
EVIDENCE: 972 passed in 21.19s
