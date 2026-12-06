# GATES круга 15 (центрирование)

## G1 — карточка круга закоммичена до регистрации; sha записана
CHECK: `python3 -m models_v2.gl3v.harj_centr --krug 15 --check`
EXPECT: ok
EVIDENCE: KARTA.json: sha карточки 25cf2ef550d3ec41; клеток 11

## G2 — все пары (id, h) и (id.T2019, h) зарегистрированы до счёта
CHECK: `ct_reg.check (входит в --check)`
EXPECT: нарушений 0
EVIDENCE: пар карточки 66; регистраций в реестре 66

## G3 — движок воспроизводит ряды K11.Jl15 побитно (dev, full, тест 2019)
CHECK: `KONTROL.json (входит в --check)`
EXPECT: ok у всех
EVIDENCE: побитно 9 из 9

## G4 — full и тест 2019 — только после DEV.csv + sha256
CHECK: `DEV.sha256 = sha256(DEV.csv)`
EXPECT: совпадает
EVIDENCE: sha e82eded5bf9faaf4

## G5 — тексты и числа воспроизводятся из таблиц и пересчёта
CHECK: `--krug 15 --check`
EXPECT: ok
EVIDENCE: STUPENI.csv, VYBOR.md, REZULTAT.md равны пересборке

## G6 — счётчики круга = реестр; итог = начало + сумма кругов
CHECK: `SCHET.json = вывод из REESTR.csv`
EXPECT: равны
EVIDENCE: full 33/4608; тест 2019 33/4485

## G7 — охрана: запрещённых путей не открыто, дат позже 03.02.2026 нет
CHECK: `OHRANA.json (входит в --check)`
EXPECT: 0 запрещённых
EVIDENCE: открыто файлов 105, запрещённых 0
