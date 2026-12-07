# GATES — В27-SLOJ (kodir), 07.12.2026; файл записан после замера `date` 18:07:47, то есть ПОСЛЕ первого счёта таблицы (отступление: карточка — до счёта, гейты — нет)

## G1 — карточка записана до счёта
CHECK: test -s docs/plany/lgbm/nh/sloj/KARTOCHKA.md && echo ok
EXPECT: ok
EVIDENCE: ok (файл создан между замерами 18:05:09 и 18:07:37 до первого счёта; точное время записи не замерялось)

## G2 — известный ответ: w = 0 не меняет ряд побитно; синтетика с известным оптимальным весом
CHECK: python3 -m pytest tests/test_gl3v_lgbm_nhs.py -q -k "znat or w0 or synth"
EXPECT: passed
EVIDENCE: тесты test_znat_w0…, test_synth_ves_1/0/polovina — в полном прогоне «21 passed in 0.85s» (rc 0)

## G3 — PIT: вес даты не зависит от целей с датой > d (мутант «незакрытая пара» ловится); мутант «опора сдвинута» ловится; порог пар
CHECK: python3 -m pytest tests/test_gl3v_lgbm_nhs.py -q -k "pit or mutant or porog"
EXPECT: passed
EVIDENCE: test_pit_…, test_mutant_nezakrytaya_para_lovitsya, test_mutant_opora_sdvinuta…, test_porog_par — в «21 passed in 0.85s»

## G4 — строки D и P без слоя воспроизводят известные М17 (шесть знаков) на трёх горизонтах
CHECK: python3 -W ignore -m models_v2.gl3v.lgbm_nhs --table
EXPECT: rc 0 (код отказывает при расхождении > 6e-7): D/P 0,267819/0,267446; 0,361472/0,369732; 0,434424/0,447892; 0,417082/0,429803
EVIDENCE: rc=0; FORMY.csv: h1 D 0,267819 P 0,267446; h5 D 0,361472 P 0,369732; h22 б/с D 0,434424 P 0,447892; с/с D 0,417082 P 0,429803

## G5 — FORMY.csv / FORMY.md (≤ 60 знаков) и траектория w
CHECK: ls docs/plany/lgbm/nh/sloj/FORMY.csv docs/plany/lgbm/nh/sloj/FORMY.md data/regen/gl3v_lgbm/nh/sloj/TRAEKTORIYA_W.csv
EXPECT: три файла
EVIDENCE: три файла есть (TRAEKTORIYA_W.csv — 7 523 строк с заголовком; ширина md проверена в коде tables.write)

## G6 — команды --full / --t19: отказ без строки разрешения, замок, синтетика
CHECK: python3 -m pytest tests/test_gl3v_lgbm_nhs.py -q -k "gate or vorota"
EXPECT: passed
EVIDENCE: test_vorota_* (4) и test_t19_* (3) — в «21 passed»; `--full --forma DS --h 5` на настоящих данных без строки в VOROTA.csv: «ОТКАЗ: нет строки «разрешено»…», rc=1, ни замка, ни чтения

## G7 — охрана замыканий ворот не нарушена
CHECK: python3 -m pytest tests/test_gl3v_lgbm_vorota_sha.py -q
EXPECT: 17 passed
EVIDENCE: 17 passed in 20.20s

## G8 — файл кода ≤ 500 строк, отчёт есть
CHECK: wc -l models_v2/gl3v/lgbm_nhs/*.py docs/plany/lgbm/nh/sloj/OTCHET_V27_SLOJ.md
EXPECT: каждый .py ≤ 500; отчёт есть
EVIDENCE: наибольший gate.py 186 строк; тесты 233 строки; отчёт — OTCHET_V27_SLOJ.md

## Реестр
закрыто 8 из 8; ABANDON: 0; pending: 0 (G1 и порядок записи гейтов — с оговоркой выше)
