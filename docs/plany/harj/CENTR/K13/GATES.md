# GATES круга 13 (центрирование)

## G1 — карточка круга закоммичена до регистрации; sha записана
CHECK: `python3 -m models_v2.gl3v.harj_centr --krug 13 --check`
EXPECT: ok
EVIDENCE: KARTA.json: sha карточки 46563ba65c63d950; клеток 278

## G2 — все пары (id, h) и (id.T2019, h) зарегистрированы до счёта
CHECK: `ct_reg.check (входит в --check)`
EXPECT: нарушений 0
EVIDENCE: пар карточки 1668; регистраций в реестре 1668

## G3 — движок воспроизводит ряды K11.Jl15 побитно (dev, full, тест 2019)
CHECK: `KONTROL.json (входит в --check)`
EXPECT: ok у всех
EVIDENCE: побитно 9 из 9

## G4 — full и тест 2019 — только после DEV.csv + sha256
CHECK: `DEV.sha256 = sha256(DEV.csv)`
EXPECT: совпадает
EVIDENCE: sha dcd2d3b78a1953f1

## G5 — тексты и числа воспроизводятся из таблиц и пересчёта
CHECK: `--krug 13 --check`
EXPECT: ok
EVIDENCE: STUPENI.csv, VYBOR.md, REZULTAT.md равны пересборке

## G6 — счётчики круга = реестр; итог = начало + сумма кругов
CHECK: `SCHET.json = вывод из REESTR.csv`
EXPECT: равны
EVIDENCE: full 834/1896; тест 2019 834/1773

## G7 — охрана: запрещённых путей не открыто, дат позже 03.02.2026 нет
CHECK: `OHRANA.json (входит в --check)`
EXPECT: 0 запрещённых
EVIDENCE: открыто файлов 3818, запрещённых 0
