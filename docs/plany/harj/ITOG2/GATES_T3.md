# Гейты Т3 — пять тестов, приведённых к определениям (06.12.2026)

Определения: журнал `docs/plany/harj/ZHURNAL.md` (толкования дирижёра 16:35). Код пакетов не правился.

G1. sha256 в README рядов — список «файл — sha256» в блоке кода; три теста сверяют sha каждого файла, каждый файл назван ровно один раз.
CHECK: python3 -m pytest -q tests/test_gl3v_harj_itog2_poteri.py::test_sha256_equal_readme tests/test_gl3v_harj_itog2_ryady_t2019.py::test_readme_sha_equal_files tests/test_gl3v_harj_itog2_ryady.py::test_readme_sha_equal_files_and_names_present
EXPECT: 3 passed
EVIDENCE: 3 passed (06.12.2026)

G2. Среднее по годам — девять лет 2017–2025, 2026 отдельной строкой; явное утверждение, что 2026 в среднее не входит.
CHECK: python3 -m pytest -q tests/test_gl3v_harj_okno_metriki.py -k "periods_years or mean_of_years"
EXPECT: 2 passed
EVIDENCE: 2 passed (06.12.2026)

G3. Доля замен — по всем строкам ряда (153 строки, 34 замены; 136 — прежнее определение), мутант «по rv > 0» пойман.
CHECK: python3 -m pytest -q tests/test_gl3v_harj_okno_metriki.py -k replacement_share
EXPECT: 1 passed
EVIDENCE: 1 passed (06.12.2026)

G4. Весь набор.
CHECK: python3 -m pytest -q tests/test_gl3v_harj_itog2_*.py tests/test_gl3v_harj_gl3_*.py tests/test_gl3v_harj_okno_*.py tests/test_gl3v_harj_paket_shirina.py
EXPECT: все прошли
EVIDENCE: 182 passed, 1 failed — `test_gl3v_harj_itog2_check.py::test_check_passes_and_writes_nothing` (не из пяти; причина: `ITOG2/ITOG.md` стр. 113 «7–18 %», пересборка по `OKNO/OTVET.md` даёт «7–17 %»). G4 не закрыт до пересборки итога автором.
