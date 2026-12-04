# GATES круга 6 (подводка)

## G1 — карточка круга (KLETKI.csv + KARTOCHKA.md) существует, sha записана
CHECK: `python3 -m models_v2.gl3v.harj_pod.pd_komanda --krug 6 --check`
EXPECT: ok
EVIDENCE: KARTA.json: sha 0415de012e1e505e; клеток 6

## G2 — все пары (id, h) и (id.T2019, h) зарегистрированы до счёта
CHECK: `pd_reg.check (входит в --check)`
EXPECT: нарушений 0
EVIDENCE: пар карточки 18; строк реестра {'reg': 36, 'res': 36}

## G3 — движок воспроизводит готовые ряды до 1e-9
CHECK: `KONTROL.json (входит в --check)`
EXPECT: ok у всех
EVIDENCE: случаев 45; наибольшее относительное расхождение 2.22e-16

## G4 — full и тест 2019 — только после DEV.csv + sha256
CHECK: `DEV.sha256 = sha256(DEV.csv)`
EXPECT: совпадает
EVIDENCE: sha 69a96bec928e6a91

## G5 — выбор по правилу журнала и тексты воспроизводятся из таблиц
CHECK: `--krug 6 --check`
EXPECT: ok
EVIDENCE: выбрана K5.k1-W6, D = 5,016 %

## G6 — счётчики круга и накопленные
CHECK: `SCHET_KRUGA.json = запись в SCHET.json`
EXPECT: равны
EVIDENCE: full 0/147; тест 2019 18/24
