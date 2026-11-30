# GATES_ARH9 — лист Р7-ARH9 (arhitektor, 30.11.2026)

CHECK запускаются из корня рабочей копии `/Users/nilysenok/Desktop/Старое/PhD_Vol_trading_gl3v`, где `D=docs/otchety/gl3v/T4/C9`.

Реестр: закрыто 10 из 10; ABANDON 0; pending 0. Все CHECK выполнены 30.11.2026 12:2x MSK (по `date`), rc 0.

G1 — архитектура цикла 9 записана: обзор, выбор и отказы с доводом, разделы 0–11.
CHECK: grep -c "^## " $D/ARH9.md
EXPECT: ≥ 12
EVIDENCE: 12

G2 — три карточки в формате C8: гипотеза, механизм и формула с лестницей и правилом, MDE, контроли и мутанты, регистрация и N, лист кодеру.
CHECK: for f in h1 h5 h22; do grep -c "^## 2. Гипотеза\|^## 3. Механизм\|^## 4. MDE\|^## 6. Контроли\|^## 8. Регистрация\|^## 10. Лист кодеру" $D/C9_CARD_$f.md; done
EXPECT: 6, 6, 6
EVIDENCE: 6, 6, 6

G3 — h1: диагностики dev воспроизводятся. Проверяются три строки: перенос h5 → h1, HX1, HG1.
CHECK: (python3 -W ignore $D/diag/d3_h1.py; python3 -W ignore $D/diag/d6_extra.py) | grep -c -F -e "√(HH½·F5) | HH½ | 0.27989" -e "HX1 = (B0·LIN·X_S1)^⅓ | HH½ | 0.27151" -e "HH½ + праздничный класс (PIT, lmean) | HH½ | 0.26803"
EXPECT: 3
EVIDENCE: 3

G4 — h5: каскад, контроль того же уровня и P5i воспроизводятся.
CHECK: (python3 -W ignore $D/diag/d5_cascade.py; python3 -W ignore $D/diag/d6_extra.py) | grep -c -F -e "F5c против каскада без M10 | без M10 | 0.36094 | 0.36278" -e "F5c против того же уровня | P5½+⅓уровень | 0.36094 | 0.36384" -e "P5i (б-П), вес по бумаге без сжатия | P5½ | 0.36732"
EXPECT: 3
EVIDENCE: 3

G5 — h22: HS22, его контроль того же уровня и отказ LV22 против плацебо воспроизводятся. Это покрывает GRU, якорь уровня и многодневную структуру: ARH9 5.2–5.3.
CHECK: (python3 -W ignore $D/diag/d6_extra.py; python3 -W ignore $D/diag/d7_h22core.py) | grep -c -F -e "HS22 = M22^⅔·P5½^⅓ | M22 | 0.49577 | 0.5109 | 2.962" -e "HS22 против того же уровня (HS22L) | HS22L | 0.49577 | 0.50252" -e "LV22 λ=0.50 против плацебо | плацебо | 0.48065 | 0.45966"
EXPECT: 3
EVIDENCE: 3

G6 — у каждой ступени ожидание dev против MDE с источником-скриптом.
CHECK: for f in h1 h5 h22; do grep -o "\`d[1-7]_[a-z0-9]*\.py\`" $D/C9_CARD_$f.md | sort -u | wc -l; grep -c "MDE" $D/C9_CARD_$f.md; done
EXPECT: в каждой карточке ≥ 2 скриптов и ≥ 3 упоминаний MDE
EVIDENCE: h1 — 3 и 4; h5 — 2 и 3; h22 — 4 и 6

G7 — листы кодеру указывают:
- владение `models_v2/gl3v/t4c9/*`;
- ряды `T4C9*`;
- порядок «регистрация до счёта».

CHECK: grep -c "t4c9\|T4C9\|до счёта" $D/ARH9.md; for f in h1 h5 h22; do grep -c "models_v2/gl3v/t4c9\|data/regen/gl3v/T4/T4C9" $D/C9_CARD_$f.md; done
EXPECT: ARH9 ≥ 5; каждая карточка ≥ 1
EVIDENCE: 9; 1, 1, 1

G8 — K1 есть только абзацем «если владелец разрешит», ступенью лестницы его нет (умолчание (111)).
CHECK: for f in h1 h5 h22; do grep -c "^## 11. Если владелец разрешит K1" $D/C9_CARD_$f.md; grep -c "^| S[0-9].*K1" $D/C9_CARD_$f.md; done
EXPECT: 1 0 в каждой карточке
EVIDENCE: 1 0, 1 0, 1 0

G9 — ничего не закоммичено. Вне `T4/C9/` ничего не записано: кода `t4c9`, рядов `T4C9*` и тестов `t4c9` нет. В C9 лежат только файлы листа.
CHECK: git log -1 --format=%h; git status --porcelain -- models_v2/gl3v/t4c9 tests | grep -c t4c9; ls data/regen/gl3v/T4 | grep -c T4C9; ls $D $D/diag
EXPECT: c8e5e81d; 0; 0; ARH9.md, C9_CARD_h{1,5,22}.md, GATES_ARH9.md, diag/{c9_common, d1_h22, d2_h5, d3_h1, d4_cal, d5_cascade, d6_extra, d7_h22core}.py
EVIDENCE: c8e5e81d; 0; 0; список совпал (GATES_ARH9.md записан этим шагом)

G10 — диагностики читают только dev. Кадр, который выходит за 2021-12-31, отказывает. Ряд XGBoost `T2S3.S1` в `d6_extra.py` — файл dev (`S1_h1_dev_s42.parquet`, даты ≤ 2021-12-30), он соединяется на ключ dev, y совпадает (max |Δy| = 0).
CHECK: grep -c "def _guard" $D/diag/c9_common.py; python3 -W ignore $D/diag/d6_extra.py | grep -c -F "|y − y_S1| max 0.0"
EXPECT: 1; 1
EVIDENCE: 1; 1 (вывод `d6_extra.py`: «HX1: строк с X_S1 21454 из 21454 ; |y − y_S1| max 0.0»)
