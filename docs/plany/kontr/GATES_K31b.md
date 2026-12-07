# GATES K31b — правки пакета I06 и свода по замечаниям V27 (1, 2, 3, 5, 8, 9) — 07.12.2026

Владение: `moex_volatility/kontr/pravila/{paket_ustoj,svod_semejstv}.py`, `tests/test_kontr_pr_k31_*.py`, выходы `PAKET_I06.md`, `PAKET_I06_*.csv`, `SVOD_SEMEJSTV.*`. `SEMEJSTVA_VSEH.csv` не изменился (cmp). Закрыто 8 из 8.

## G1 6в: два Шарпа раздельно, числа по файлу
CHECK: `python3 -m pytest tests/test_kontr_pr_k31_paket.py -q -p no:cacheprovider -k "6v or interval"`
EXPECT: passed; див. зак. S1: таблица 79,7 %, ряд 85,4 % (пункт 1 `VERIFY_PAKET_I06.md`)
EVIDENCE: `38 passed` (оба файла k31); test_6v_dva_sharpa_nazvany_i_ne_smeshany, test_interval_ryada_izvestnyj_otvet. Закрыт.

## G2 формула SE с корнем, одна запись
CHECK: тот же тест (формула в тексте = `√((1 − γ₃·SR + (γ₄ − 1)/4·SR²) / n)`, `(γ₄ − 3)` отсутствует); мутанты se_sharpe падают
EVIDENCE: passed. Закрыт.

## G3 соседи: E03, E02, E06 внутри; правило словами; блок фильтра — одно отличие
CHECK: test_sosedi_otkrytye_ne_bolee_dvuh_parametrov, test_blok_filtra_odno_otlichie
EVIDENCE: passed; соседей 9: E02, E03, E06, G20, I07, I09, J07, J08, J22. Закрыт.

## G4 5б: сделки S1 и S2 оба
CHECK: test_5b_chisla_sdelok_oboih
EVIDENCE: passed (столбцы `сд.S1`, `сд.S2`, ширина 58). Закрыт.

## G5 свод: лучший без дефектных, D06 в оговорке, спорные отнесения; суммы 728 / 364 / 64 / 44 / 9
CHECK: test_D06_ne_luchshij_v_tablice_a_v_ogovorke, test_spornye_otneseniya_sovpadayut_s_tablicej, test_summy_728_44_9
EVIDENCE: passed; «отставание от индекса»: E02† 0,87 (круг 5); D06 0,87 (круг 4) в оговорке. Мутант (дефектные не исключены) даёт D06 — test_mutant_defektnye_ne_isklyucheny. Закрыт.

## G6 тесты k31 зелёные
CHECK: `python3 -m pytest tests/test_kontr_pr_k31_paket.py tests/test_kontr_pr_k31_svod.py -q -p no:cacheprovider`
EVIDENCE: `38 passed`. Закрыт.

## G7 повтор побайтно
CHECK: test_povtor_pobajtno (оба файла); `cmp SEMEJSTVA_VSEH.csv` до и после
EVIDENCE: passed; SEM_SAME. Закрыт.

## G8 `git status --short`: только файлы владения
EVIDENCE: из моих — `paket_ustoj.py`, `svod_semejstv.py`, два теста k31, выходы, `GATES_K31b.md`; остальное (`PAKET_I06_pravila.md`, тест круга 18) — другие агенты. Закрыт.
