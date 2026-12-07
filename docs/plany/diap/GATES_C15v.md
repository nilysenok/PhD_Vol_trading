# GATES — Ц15в «Тесты предела дня и индекса» (C15_pravki_po_ocenke.md; только тесты), kodir, 07.12.2026

Владение: `tests/diap/test_c_c11_predel.py`, `tests/diap/test_c_c11_indeks.py`, этот файл. Код `scripts/diap/**` не менялся.
Мутации — в копиях каталога вне репозитория (`<сессия>/scratchpad/c15_m0 … c15_m6`), загружаются через `C_DIAP_SKRIPTY`:
m0 — без мутации (контроль); m1 — `c_predel_dnya.py:52` `poz[t][s:e]` вместо `[max(s-1,0):e]`; m5 — `c_predel_dnya.py:68`
без `p[e - 1] != 0.0`; m6 — `c_indeks.py:55` `side="right"` вместо `"left"` (I0 — закрытие сегодняшнего дня).
Ожидания новых тестов — из `C_KONTRAKT_DOP4.md` раздел 4 (разрыв ночной позиции входит в результат дня; отрезки, начинающиеся
в следующие дни, не трогаются), не из кода.

## G1 — два новых теста предела дня и правка пути каталога кода в тесте индекса
CHECK: python3 -m pytest tests/diap -q -k "test_c_c11_predel or test_c_c11_indeks"
EXPECT: 0 failed
EVIDENCE: 36 passed, 2230 deselected in 1.76s

## G2 — мутация (а) `c_predel_dnya.py:52`: тест падает на копии, проходит на рабочей
CHECK: C_DIAP_SKRIPTY=<c15_m1> python3 -m pytest tests/diap/test_c_c11_predel.py -q
EXPECT: failed = 1 (test_razryv_pri_zakrytii_nochnoj_pozicii_…)
EVIDENCE: 1 failed, 19 passed (test_razryv_pri_zakrytii_nochnoj_pozicii_na_otkrytii_vhodit_v_rezultat_dnya_vhody_togo_zhe_dnya_snyaty);
контроль c15_m0: 20 passed; рабочая копия: 20 passed

## G3 — мутация (б) `c_predel_dnya.py:68`: тест падает на копии, проходит на рабочей
CHECK: C_DIAP_SKRIPTY=<c15_m5> python3 -m pytest tests/diap/test_c_c11_predel.py -q
EXPECT: failed = 1 (test_otrezok_nachinayushchijsya_na_sleduyushchij_den_ne_snimaetsya)
EVIDENCE: 1 failed, 19 passed (test_otrezok_nachinayushchijsya_na_sleduyushchij_den_ne_snimaetsya)

## G4 — мутация I0 (утечка сегодняшнего закрытия индекса): ловится файлом индекса отдельно и запуском `-k test_c_c11`
CHECK: C_DIAP_SKRIPTY=<c15_m6> python3 -m pytest tests/diap/test_c_c11_indeks.py -q;
C_DIAP_SKRIPTY=<c15_m6> python3 -m pytest tests/diap -q -k test_c_c11
EXPECT: failed ≥ 1 в обоих
EVIDENCE: файл индекса: 4 failed, 12 passed (ruchnoj_primer_m10, net_I0_nan, porcha_indeksa_posle_T, zagruzit_stolbec_est_sdvig_i_kesh);
`-k test_c_c11`: 9 failed, 231 passed; контроль c15_m0 на файле индекса: 16 passed

## G5 — прежние тесты не ослаблены
CHECK: git diff -U0 tests/diap/test_c_c11_predel.py tests/diap/test_c_c11_indeks.py
EXPECT: в predel — только добавленные строки двух тестов; в indeks — `import os` и строка `sys.path.insert` с `C_DIAP_SKRIPTY`
EVIDENCE: так и есть (изменённых утверждений прежних тестов нет)
