# GATES K15-10a — варианты круга 10 в JSON, толкования, тест-сверка (без счёта) — 06.12.2026

G1: 24 JSON J01…J24 загружаются движком и равны таблицам карточки
- CHECK: `python3 -m pytest tests/test_kontr_pr_krug10_karta.py -q`
- EXPECT: все тесты passed
- EVIDENCE: 55 passed in 0.55s (06.12.2026)

G2: `KARTOCHKA_10.json` — список J01…J24 по порядку, `popytka_nachalo` 453, два ключа
- CHECK: тест `test_spisok_i_klyuchi_kartochki_kruga_10` (входит в G1)
- EXPECT: passed
- EVIDENCE: passed (в составе 55 passed)

G3: толкования Р116…Р127 записаны
- CHECK: тест `test_tolkovaniya_zapisany`
- EXPECT: passed
- EVIDENCE: passed (в составе 55 passed)

G4: мутанты сверки пойманы (44 мутанта) и хэши 24 вариантов различны и отличны от прежних
- CHECK: тесты `test_myutanty_kartochek_pojmany`, `test_heshi_24_razlichny_i_otlichny_ot_prezhnih`
- EXPECT: passed
- EVIDENCE: passed (в составе 55 passed)

G5: только новые файлы владения; счёт не запускался
- CHECK: `git status --short | grep -i -e kontr -e krug10`
- EXPECT: только новые файлы владения (J*.json, KARTOCHKA_10.json, KRUG_10_opredeleniya.md, тест, GATES); `moex_volatility/kontr/out/` — не мой (был до задания)
- EVIDENCE: 24 J*.json + KARTOCHKA_10.json + KRUG_10_opredeleniya.md + тест + GATES — все `??`; изменённых существующих файлов нет; `krug` и показатели не запускались
