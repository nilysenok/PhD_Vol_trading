# GATES_L7 — (143): строка C1 h5 в таблице HAR-J (03.12.2026)

Изменение: `models_v2/gl3v/otd/harj.py` — фаза «минимальная версия UPR11» (роль `extra:минимальная, коэффициенты фиксированы`) и сложность версий UPR11 вне SLOZHNOST_V2 из `UPR11/decisions_HJ<h>.json` (признаки = наклоны + сигма, параметры сверены с входами манифеста). Числа — из `FIX_h5.json` и решения, не литералами.
Производные — генератором: `OTD_HARJ.{md,csv}`; в `OTD_T1.md`, `OTD_HYB.md` изменена только строка «Код: git / sha256 модулей» (формат генератора).

G1. Строка `UPR11.HJ5.C1`, роль «минимальная, коэффициенты фиксированы», QLIKE 0,6890.
CHECK: `grep -n "UPR11.HJ5.C1" docs/otchety/gl3v/OTD/OTD_HARJ.md`
EXPECT: строка роли «минимальная, коэффициенты фиксированы», М17 full 0,6890
EVIDENCE: строка 28: `UPR11.HJ5.C1 | 5 | … | минимальная, коэффициенты фиксированы | да | 2 | 3 | 0,3847 | 0,6890 | …`. Рекомендованная «нет»: в таблице нет слов «и рекомендованная» у роли (признак `recommended` false в FIX_h5.json). Закрыт.

G2. S1 рекомендованная; строк UPR11 три.
CHECK: `grep -c "^| UPR11.HJ" docs/otchety/gl3v/OTD/OTD_HARJ.md`; роль S1 в строке 27
EXPECT: 3; «простая и рекомендованная» у S1
EVIDENCE: 3 (HJ1.R9, HJ5.S1, HJ5.C1); S1 — «простая и рекомендованная». Закрыт.

G3. CHECK: `python3 -W ignore -m models_v2.gl3v.otd.build --check`
EXPECT: rc 0
EVIDENCE: «сверка ок», rc 0. Закрыт.

G4. CHECK: `python3 -m pytest -q -p no:cacheprovider tests/test_gl3v_r13_otd.py tests/test_gl3v_r14*.py -k "otd or harj or hj5"`
EXPECT: красные поимённо
EVIDENCE: 12 passed, 0 красных (с символическими ссылками на ряды из `PhD_Vol_trading_gl3v/data/regen/gl3v`; без них 2 failed + 3 errors из-за отсутствия рядов). Теста, закрепляющего «две строки UPR11», среди выбранных нет. Закрыт.

G5. CHECK: `git diff --stat gl3-v..HEAD`
EXPECT: только файлы владения, один коммит
EVIDENCE: см. отчёт (коммит после записи этого файла). Закрыт при коммите.
