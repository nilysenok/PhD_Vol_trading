# GATES K15-9a — варианты круга 9 в JSON, толкования, тест-сверка (без счёта)

G1. 26 JSON (I01…I26) загружаются движком и равны таблицам карточки (тест)
CHECK: python3 -m pytest tests/test_kontr_pr_krug9_karta.py -q -k "ravny or zagruzka or tablica or osobye or ansambl"
EXPECT: все прошли, код 0
EVIDENCE: 55 passed, 4 deselected (06.12.2026)

G2. KARTOCHKA_9.json — 26 вариантов по порядку, 401, два ключа
CHECK: python3 -m pytest tests/test_kontr_pr_krug9_karta.py -q -k spisok
EXPECT: 1 passed
EVIDENCE: 1 passed, 58 deselected

G3. Толкования Р106–Р115 записаны в KRUG_9_opredeleniya.md
CHECK: python3 -m pytest tests/test_kontr_pr_krug9_karta.py -q -k tolkovaniya
EXPECT: 1 passed
EVIDENCE: 1 passed, 58 deselected

G4. Мутанты сверки пойманы; хэши 26 различны и отличны от E, G, H
CHECK: python3 -m pytest tests/test_kontr_pr_krug9_karta.py -q -k "myutanty or heshi"
EXPECT: 2 passed
EVIDENCE: 2 passed, 57 deselected; весь файл: 59 passed

G5. Только новые файлы владения; счёт не запускался
CHECK: git status --short | grep -v '^?? moex_volatility/kontr/out/'
EXPECT: только новые (??) файлы из владения K15-9a
EVIDENCE: 26 I*.json, KARTOCHKA_9.json, KRUG_9_opredeleniya.md, тест, GATES — все «??»; изменённых (M) нет; krug и показатели не запускались (moex_volatility/kontr/out/ уже был неотслеживаемым до начала работы)
