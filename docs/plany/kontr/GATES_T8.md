# GATES T8 — 07.12.2026

G1 три теста зелёные. CHECK: pytest dannye_stavka + k25_oshibki + k35_hesh. EVIDENCE: 46 passed.
G2 CHECK: git diff ... | grep "^-" | grep -v "^---" | grep -c assert. EVIDENCE: 0 (удалённых assert нет). Изменённые строки: 3 строки `S.stavka(...)` -> `ryad="prezhnij"` (прежний ряд побитно прежний; assert внутри `proverit_ravenstvo_2022` и тела теста не тронуты); `("rezhim_vol_min","cena_z")` -> `+ "obem_z"` в эталоне `hesh_do_k25` (тот же обход null-ключей с умолчанием, assert не тронут).
G3 мутант 1 (stavka(ryad="prezhnij") отдаёт основной ряд): test_na_2022_plus_pobitno_ravna_prezhnej FAILED. Мутант 2 (`dop.obem_z = null` входит в хэш): test_hesh_kartochek_bez_rang_raven_prezhnemu FAILED. Скрипт: scratchpad/t8/mut.py.
G4 весь tests/test_kontr_pr_*.py: 1 failed, 2565 passed; упал test_kontr_pr_krug22_karta.py::test_tolkovaniya_zapisany (нет `ekstremum` в тексте толкований) — вне владения T8, к K32a/K35 не относится. НЕ ЗАКРЫТ.
G5 правлены два файла тестов: закрыт.
