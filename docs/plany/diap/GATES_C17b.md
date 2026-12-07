# GATES Ц17б «Поля, фразы, соседи» (круг 12, 07.12.2026)

Контракт: `C_KONTRAKT_DOP5.md` раздел 1, раздел 7 (пакет), раздел 8 (15 записей), раздел 9 (строка Ц17б). Владение: `scripts/diap/c_variant.py`,
`scripts/diap/luchshij_c_tekst.py`, `scripts/diap/luchshij_c_ustoj.py`, `tests/diap/test_c_c12_polya.py`. `C12_varianty.json` не пишется (дирижёр).

G1. Все Т листа написаны и проходят.
CHECK: python3 -m pytest tests/diap/test_c_c12_polya.py -q
EXPECT: 0 failed
EVIDENCE: 70 passed in 0.74s

G2. Хэши всех строк `cel/reestr.csv` равны (новые поля по умолчанию выключены, в канон не пишутся).
CHECK: python3 -m pytest tests/diap/test_c_c12_polya.py -q -k reestr
EXPECT: passed, 0 failed
EVIDENCE: 2 passed, 68 deselected (хэши всех 763 строк реестра равны; описания B5, B6 есть в реестре)

G3. Каждая М поймана (мутация → упавший тест): null в каноне; поле принято во `vtoroe`; `chast_vyhod` принят у S5; хэш без умолчаний поля.
CHECK: C_DIAP_SKRIPTY=<копия с мутацией> python3 -m pytest tests/diap/test_c_c12_polya.py -q
EXPECT: падение на каждой мутации
EVIDENCE: 4 из 4 пойманы (мутация → упавшие тесты):
- null в каноне (`tf_sobytij: None` пишется) → 4 failed (test_hashi_vsekh_strok_reestra_prezhnie, test_null_ne_v_kanone_i_hash_prezhnij, test_b5_sovpadaet_s_reestrom_803, test_ves_atr_i_1_n_s_otborom_u_kontrolej);
- поле принято во `vtoroe` (убраны из NELZYA_VO_VTOROM) → 3 failed (test_pole_vo_vtoroe_i_kandidatah_otkaz ×3);
- `chast_vyhod` принят у S5 → 2 failed (test_otkaz_razdela_1[32], test_chast_vyhod_u_s5_otkaz_hot_i_s_vtoroe);
- хэш без умолчаний (`predel = null` не пишется) → 1 failed (test_kanon_otbor_polnyj_umolchaniya_podstavleny).

G4. Прежние тесты не сломаны.
CHECK: python3 -m pytest tests/diap -q -k test_c_
EXPECT: 0 failed (или названные в ответе)
EVIDENCE: 1324 passed, 1088 deselected in 150.09s (0 failed)

G5. Файл ≤ 500 строк, функция ≤ 60 строк.
CHECK: wc -l scripts/diap/c_variant.py scripts/diap/luchshij_c_tekst.py scripts/diap/luchshij_c_ustoj.py
EXPECT: каждый ≤ 500
EVIDENCE: c_variant 378, luchshij_c_tekst 450, luchshij_c_ustoj 335 строк; новые функции ≤ 25 строк
