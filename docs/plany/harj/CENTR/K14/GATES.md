# GATES круга 14 (центрирование)

## G1 — карточка круга закоммичена до регистрации; sha записана
CHECK: `python3 -m models_v2.gl3v.harj_centr --krug 14 --check`
EXPECT: ok
EVIDENCE: KARTA.json: sha карточки c1de6b3c2e174630; клеток 893

## G2 — все пары (id, h) и (id.T2019, h) зарегистрированы до счёта
CHECK: `ct_reg.check (входит в --check)`
EXPECT: нарушений 0
EVIDENCE: пар карточки 5358; регистраций в реестре 5358

## G3 — движок воспроизводит ряды K11.Jl15 побитно (dev, full, тест 2019)
CHECK: `KONTROL.json (входит в --check)`
EXPECT: ok у всех
EVIDENCE: побитно 9 из 9

## G4 — full и тест 2019 — только после DEV.csv + sha256
CHECK: `DEV.sha256 = sha256(DEV.csv)`
EXPECT: совпадает
EVIDENCE: sha cefe1996236376fe

## G5 — тексты и числа воспроизводятся из таблиц и пересчёта
CHECK: `--krug 14 --check`
EXPECT: ok
EVIDENCE: STUPENI.csv, VYBOR.md, REZULTAT.md равны пересборке

## G6 — счётчики круга = реестр; итог = начало + сумма кругов
CHECK: `SCHET.json = вывод из REESTR.csv`
EXPECT: равны
EVIDENCE: full 2679/4575; тест 2019 2679/4452

## G7 — охрана: запрещённых путей не открыто, дат позже 03.02.2026 нет
CHECK: `OHRANA.json (входит в --check)`
EXPECT: 0 запрещённых
EVIDENCE: открыто файлов 12824, запрещённых 0
