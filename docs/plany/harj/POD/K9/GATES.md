# GATES круга 9 (подводка)

## G1 — карточка круга (KLETKI.csv + KARTOCHKA.md) существует, sha записана
CHECK: `python3 -m models_v2.gl3v.harj_pod.pd_komanda --krug 9 --check`
EXPECT: ok
EVIDENCE: KARTA.json: sha ab550fb3d4d2eec4; клеток 16

## G2 — все пары (id, h) и (id.T2019, h) зарегистрированы до счёта
CHECK: `pd_reg.check (входит в --check)`
EXPECT: нарушений 0
EVIDENCE: пар карточки 96; строк реестра {'reg': 96, 'res': 96}

## G3 — движок воспроизводит готовые ряды до 1e-9
CHECK: `KONTROL.json (входит в --check)`
EXPECT: ok у всех
EVIDENCE: случаев 21; наибольшее относительное расхождение 2.22e-16

## G4 — full и тест 2019 — только после DEV.csv + sha256
CHECK: `DEV.sha256 = sha256(DEV.csv)`
EXPECT: совпадает
EVIDENCE: sha 323cc9176172f7ef

## G5 — выбор по правилу журнала и тексты воспроизводятся из таблиц
CHECK: `--krug 9 --check`
EXPECT: ok
EVIDENCE: выбрана K9.B60-W55, D = 2,914 %

## G6 — счётчики круга и накопленные
CHECK: `SCHET_KRUGA.json = запись в SCHET.json`
EXPECT: равны
EVIDENCE: full 48/270; тест 2019 48/147
