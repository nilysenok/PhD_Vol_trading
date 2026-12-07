# GATES В32-T19G

G1 карточка раньше счёта
CHECK: python3 -c "import os;print(os.stat('docs/plany/lgbm/nh/t19g/KARTOCHKA.md').st_mtime < os.stat('docs/plany/lgbm/nh/t19g/VYBOR.csv').st_mtime)"
EXPECT: True
EVIDENCE: pending

G2 тесты пакета
CHECK: python3 -m pytest tests/test_gl3v_lgbm_nht7.py -q
EXPECT: все passed
EVIDENCE: pending

G3 известный ответ: члены по 2017 и 2018 совпадают с VIDY.md до 4 знаков
CHECK: python3 -m models_v2.gl3v.lgbm_nht7 (вывод сверки)
EXPECT: расхождений нет (или показаны оба числа и объяснение)
EVIDENCE: pending

G4 14 кандидатов и «по правилу: X» в VYBOR.md
CHECK: python3 -m models_v2.gl3v.lgbm_nht7 ; grep "по правилу" docs/plany/lgbm/nh/t19g/VYBOR.md
EXPECT: 14 строк, строка правила
EVIDENCE: pending

G5 сухой прогон выбранного
CHECK: python3 -m models_v2.gl3v.lgbm_nht5 --t19 --cand <X> --dry --data-root /Users/nilysenok/Developer/PhD_Vol_trading_gl3v
EXPECT: rc 0, замка нет, потерь 2019 нет
EVIDENCE: pending

G6 охрана sha ворот не нарушена
CHECK: python3 -m pytest tests/test_gl3v_lgbm_vorota_sha.py -q
EXPECT: 17 passed
EVIDENCE: pending
