# GATES T12 — тест K28 о допустимой sila у S2 после K42

Причина: K42 расширил `SILA_SID["S2"]` в `razryv_otkr.py` (добавлены `z`, `polosa_doh`); прежний тест требовал ошибку для S2 = z. У `nochnoj` S2 по-прежнему только `polosa`.
Тест `test_sila_s1_tolko_z_s2_tolko_polosa` заменён на `test_dopustimye_sily_po_strategiyam` (перебор S1 и S2 по z, polosa, polosa_razryva, polosa_10m, polosa_doh, x для обоих блоков).
Число проверок (assert + pytest.raises) в тесте: было 4 (2 блока x 2), стало 9 в теле + циклы; удалённых без замены — 0 (прежние «polosa у обеих — ошибка» сохранена; «z у обеих — ошибка» сохранена для nochnoj).

G1 CHECK: `python3 -m pytest tests/test_kontr_pr_k28_*.py tests/test_kontr_pr_k42_*.py -q -p no:cacheprovider`
EXPECT: все зелёные
EVIDENCE: 318 passed in 17.65s

G2 CHECK: мутант в копии (scratchpad/t12/m2): `SILA_SID["S1"] = ("z", "polosa")` в razryv_otkr.py; запуск `-k dopustimye_sily`
EXPECT: тест падает
EVIDENCE: 1 failed (DID NOT RAISE VariantOshibka, test_kontr_pr_k28_oshibki.py:105)

G3 CHECK: `git diff --stat -- tests`
EXPECT: один тестовый файл
EVIDENCE: tests/test_kontr_pr_k28_oshibki.py | 28 insertions, 5 deletions
