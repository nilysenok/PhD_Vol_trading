# GATES — А5, свежий разбор текстов пакета HAR-J, analitik, 06.12.2026 17:41

## G1 — список правок с файлом и строкой, по убыванию «польза / труд»
CHECK: grep -c '^| *[0-9]' docs/plany/harj/CENTR/RAZBOR_TEKSTOV.md
EXPECT: не меньше 20 строк правок
EVIDENCE: 29 (код 0); 29 правок в таблице разд. 1, каждая расписана ниже

## G2 — перепись таблиц шире 60 знаков по десяти файлам, запуском
CHECK: python3 tmp/harj_razbor_a/shirina.py
EXPECT: по каждому из 10 файлов: число таблиц, из них шире 60; совпадает с RAZBOR_TEKSTOV.md, раздел 3
EVIDENCE: ITOG 22/18; README 5/4; DLYA_POTREBITELEJ 0/0; OKNO 29/0; LITERATURA 2/0; RASSLEDOVANIE 4/0; GLAVA3 11/10; K12/REZULTAT 3/0; K13/REZULTAT 3/0; K13/VYBOR 2/0; «ИТОГО: таблиц 81, шире 60: 32» — как в разд. 3

## G3 — пример чтения файлов потерь и рядов из ryady/README.md запущен как написан
CHECK: python3 tmp/harj_razbor_a/primer_readme.py
EXPECT: каждый пример — работает / не работает; числа против названных в README
EVIDENCE: 4 блока: :44 работает (0.46437869 0.42550075); :78 работает (A 0.882000, B 0.884785, T 0.464379); :89 НЕ работает (NameError: name 'a' is not defined), с подстановкой a = OK.RAS h22 сумма d_t = М17(b) − М17(a) = 0.055465857; :115 работает (0.8820003200)

## G4 — числа текстов сверены с csv рядом
CHECK: python3 tmp/harj_razbor_a/sverka_chisel.py; python3 tmp/harj_razbor_a/otkl_period2.py; python3 tmp/harj_razbor_a/acf_dm.py; python3 tmp/harj_razbor_a/t2019_vs_full.py
EXPECT: перечень сверок и расхождений; каждое расхождение — в RAZBOR_TEKSTOV.md
EVIDENCE: напечатанные числа совпали (проценты OKNO к базе ≤ 2.1e-14; М17 периода Б сборкой 0.489608/0.723926/0.881634 = OKNO; январские строки 0.1020/0.4751/0.5909; счётчики README:73). Расхождения определений: замены 141 (все строки) против 140 (rv>0) — п. 12; среднее годовых Б с 2026 — п. 7; период Б базовой +2.00/−2.17/−2.04 % — п. 1; окна совпадают 2017–2021 — п. 2; DM лаг 9: +1.31 p 0.19 — п. 3; full-2019 против T2019 разница h пар — п. 17

## G5 — требования владельца (блок 8 «Формат» 1–6, «Что делать» 4–6; блок 7 п. 2, 3): есть / нет / частично
CHECK: grep -c '^| [БФ]' docs/plany/harj/CENTR/RAZBOR_TEKSTOV.md
EXPECT: 11 строк (6 + 3 + 2)
EVIDENCE: 11 (код 0)

## G6 — что можно и нельзя утверждать в абзаце 2.2.2 и ответе рецензенту
CHECK: grep -n '^## 5' docs/plany/harj/CENTR/RAZBOR_TEKSTOV.md
EXPECT: раздел 5 есть, числа — из OKNO.md/OKNO_*.csv с путями
EVIDENCE: «145:## 5. Абзац 2.2.2 и ответ на замечание Пересецкого» (код 0); числа со строками OKNO.md

## G7 — таблицы моих двух файлов не шире 60 знаков
CHECK: python3 tmp/harj_razbor_a/shirina.py --moi
EXPECT: 0 таблиц шире 60
EVIDENCE: «ИТОГО: таблиц 4, шире 60: 0»

## ABANDON
(нет)

## Реестр
закрыто 7 из 7; ABANDON: 0; pending: 0
