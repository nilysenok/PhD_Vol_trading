# GATES Ц11у — последние стыки и прежние тесты отчёта (06.12.2026)

G1 CHECK: `python3 -m pytest tests/diap -q -k test_c_` | EXPECT: 0 failed | EVIDENCE: 914 passed, 1088 deselected (до правок: 14 failed, 880 passed)
G2 CHECK: свои три мутации — `test_mutaciya_poisk_v_peresch_ubran_lovitsya`, `test_mutaciya_peresch_vne_sverki_s_git_lovitsya`, `test_mutaciya_usloviya_s6_primeneny_k_s5_lovitsya` (+ `test_mutaciya_para_ignoriruetsya_pri_stress_lovitsya`) в `test_c_c10_styki2.py` | EXPECT: passed (мутант роняет тело проверки) | EVIDENCE: passed в составе G1
G3 CHECK: хэш описания каждой из строк `cel/reestr.csv` (`hash_opisaniya(normalizovat(opisanie))`) | EXPECT: 365 строк, 0 расхождений | EVIDENCE: «365 строк; расхождений: 0»
G4 CHECK: `python3 scripts/diap/c_dividendy.py --sverka --check` | EXPECT: код 0 | EVIDENCE: код=0 (172 выплаты, медиана 0,823, в диапазоне 0,884)
G5 CHECK: `wc -l scripts/diap/c*.py scripts/diap/luchshij_c*.py` | EXPECT: ≤ 500 | EVIDENCE: наибольший c_dannye.py 435

## «Было → стало» (прежние тесты отчёта)
Раскладка: А — проверка V (колонки `S5 кр.8, S6 кр.8, S5 отб., S6 отб.`), Б — разработка R, таблица В, V25, «Устойчивость», «Январь–февраль 2026», сдвиг выхода. Помощник `bloki(t)` режет файл на разделы.

`test_c_otchet.py`
1. `test_tablica_izvestnyj_otvet`: «S5 разр./пров., S6 разр./пров.» → Шарп/доходность/отставания/мера в Б (разр., кр.8) и А (пров., кр.8); «№ варианта №2 №2 №3 №3» → «№2 №3 — —» в А и Б; «Мера пары разр. 50,0; пров. 75,0» → «кр.8 75,0; отб. —» + мера пары разработки (50,0) и планка (1) — на уровне `_tablica_okna(..., "R")`, не в тексте (см. ниже).
2. `test_bez_otkrytij_pochertki_i_luchshij_po_razrabotke`: «Шарп 0,64 — 2,06 —» → Б «0,64 2,06 — —» и А «— — — —»; «Мера пары разр. 50,0; пров. —» → «кр.8 —; отб. —»; хвостовое «S5: —, S6: —» (с `or`, т. е. слабое) → строки «Шарп», «Дней» блока января–февраля 2026 — тире.
3. `test_luchshij_pravilo_konstanta_pole_karty_ignoriruetsya`: «№ варианта №1 №1 — —» → «№1 — — —» в А и Б.
4. `test_yanvar_malo_dnej`: строка «S5: Шарп …; мало дней» (n 20 / 30) → «  мало дней (< 30): S5 кр.8» под таблицей, срез строится из дней открытия (`chitat_dni`); границы 29 / 30 дней и ровное «Дней» в таблице.
5. `test_vtoraya_tablica_v25`: «Шарп 0,64 0,50» рядом → R в Б, V в А, V25 в отдельной таблице (колонка кр.8).

`test_c_otchet_dop.py`
6. `test_prosmotry_proverki_i_pometka_posle_prosmotra`: тот же текст проверки; добавлено `sha_koda` строк реестра = текущему (отбор № 9–10 без пересчёта отказывает — это объявленная смена, проверяется в `test_c_c10_otchet.py`).
7. `test_blok_krug_8_otdelno_ot_vseh_otkrytij`: «№2 №2 №3 №3» → «№1 №3 №2 —» (№2 открыт 9-м — в колонке отбора, №1 и №3 — кр.8); блок «Круг 8» без изменений.
8. `test_vse_novye_stroki_est_i_shirina_ne_bolshe_60`: тот же перечень меток и ширина; добавлено `sha_koda`.

Потеря предмета: «Мера пары разработки» и «Планка разработки» (было «разр. 50,0», «Планка: разр. 1») в тексте отчёта больше не печатаются (ДОП3 раздел 6: мера пары и планка — под таблицей проверки); утверждение сохранено на уровне функции `_tablica_okna(..., "R")`.

## Стык и допуск
- `luchshij_c_peresch._chitat_i_poschitat`: `VO._pokaz_okon` → `VO.pokaz_vorot`; `test_c_peresch.py`: `V26_n_dnej == ""` → число дней окна V26 (теперь считается как у открытия).
- `c_dannye._rezultat_v_nastoyashchih`: + `F_PERESCH`; `c_vorota_sverka.FAJLY_GIT`: + `peresch.csv`, `propuska_peresch.csv`.
- `c_stress`: `stress` — список или словарь; `para_bez_polya` при `stress`; `SS`, `sh_god_min` в `STRESS_KOLONKI`.
