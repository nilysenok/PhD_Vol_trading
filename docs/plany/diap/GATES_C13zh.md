# GATES_C13zh — описания вариантов карточки C11 и сквозные тесты стыков (07.12.2026)

Каталог: `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_diap`. Код `scripts/diap/**` не менялся; показатели вариантов не считались и не смотрелись
(кроме Шарпа R варианта 708 по п. 2в задания). Закрыто 10 из 10; незакрытых и ABANDON нет.

- **G1** 22 варианта (S5 801–812, S6 901–910) читаются `c_progon.chitat_kartochku`, проходят `c_variant.normalizovat` (идемпотентно) и `hash_opisaniya`.
  CHECK: `python3 -m pytest tests/diap/test_c_c11_styki.py -q -k kartochka`
  EXPECT: 1 passed
  EVIDENCE: 1 passed (весь файл: `13 passed in 2.63s`).
- **G2** 22 хэша различны.
  CHECK: тот же тест (`len(set(h.values())) == 22`); отдельно `c_variant`-цикл по карточке — `22 22`.
  EXPECT: 22 различных хэша.
  EVIDENCE: `22 22` (вариантов, различных хэшей).
- **G3** хэш 812 = хэш 603 = строка реестра 496; другие 21 хэш в `cel/reestr.csv` не встречаются.
  CHECK: тот же тест (`s496["hash"] == h[812]`, список чужих совпадений пуст).
  EXPECT: passed.
  EVIDENCE: passed; отдельно `812==reestr496 True`, «в реестре: [812]».
- **G4** три поля сразу через `poschitat` на синтетике: пропуск по индексу (столбец — настоящий `c_indeks.stolbec`), пропуск перед перерывом, причина `predel_dnya`.
  CHECK: `python3 -m pytest tests/diap/test_c_c11_styki.py -q -k "propusk or predel or stolbec"`
  EXPECT: все passed.
  EVIDENCE: passed (в полном прогоне файла 13 passed).
- **G5** порча цен и индекса после T не меняет позиции до T; двойник по размеру (0,5 и 0,25) с пределом дня: ряд = ряд × s, сделки те же.
  CHECK: `python3 -m pytest tests/diap/test_c_c11_styki.py -q -k "porcha or dvojnik"`
  EXPECT: 3 passed.
  EVIDENCE: 3 passed.
- **G6** настоящие данные разработки (`zagruzit("razrabotka","M10")`): 708 с выключенными новыми полями даёт Шарп R строки 513 (до 1e-6); 708 + `propusk_pered_pereryvom: 2` — нет ночных входов базы в дни перед перерывом (контроль без поля: 305 таких отрезков).
  CHECK: `python3 -m pytest tests/diap/test_c_c11_styki.py -q -k 708`
  EXPECT: 2 passed.
  EVIDENCE: 2 passed; Шарп R 708 = 2,8023534 (строка 513: 2,802353), сделок 1818, с полем 1514, нарушений 0.
- **G7** мутация М1 (нет столбца `ind_izm` → «всё разрешено») поймана.
  CHECK: `C_DIAP_SKRIPTY=<копия с мутацией> python3 -m pytest tests/diap/test_c_c11_styki.py -q`
  EXPECT: падает `test_net_stolbca_ind_izm_otkaz_a_ne_tihij_vhod`.
  EVIDENCE: `FAILED …test_net_stolbca_ind_izm_otkaz_a_ne_tihij_vhod`; `1 failed, 9 passed, 2 skipped` (2 теста настоящих данных пропущены: в копии каталога нет путей к данным).
- **G8** мутация М2 (предел дня по основе до `vtoroe`) поймана.
  CHECK: то же с копией М2.
  EXPECT: падают тесты предела дня.
  EVIDENCE: `4 failed`: `test_predel_dnya_prichina_v_sdelkah…`, `test_predel_dnya_posle_vtoroe_vhod_vtorogo_pravila_posle_srabatyvaniya_snyat`, `test_dvojnik…[0.5]`, `[0.25]`.
- **G9** мутация М3 (перерыв по дням самой бумаги) поймана.
  CHECK: то же с копией М3.
  EXPECT: падает `test_pereryv_po_obshchemu_kalendaryu_a_ne_po_dnyam_bumagi`.
  EVIDENCE: `1 failed, 9 passed, 2 skipped`, упал названный тест. Копии мутаций — в папке сессии (вне репозитория); возврат — файл репозитория не менялся.
- **G10** общий прогон: `python3 -m pytest tests/diap -q -k test_c_`.
  EXPECT: 0 failed (или названные падающие тесты чужих листов).
  EVIDENCE: `2 failed, 1169 passed, 1088 deselected in 73.06s`: `test_c_c10_otchet.py::test_kazhdoe_novoe_pole_daet_frazu` и `test_c_c11_ustoj.py::test_novyj_rezhim_zamok_soseda_uzhe_est_otkaz` — листы Ц13е (`luchshij_c*`, фразы трёх полей и режим соседей), идут параллельно, не мои; в `test_c_c11_styki.py` — 13 passed.

## Отступления и примечания
- Отступление: `primechanie` у 901–906 — сетка считала перерыв по дням самой бумаги, движок — по общему календарю K (ДОП4 раздел 12 п. 4; карточка C11 раздел 2). Остальные 16 вариантов записаны точно.
- Пометки «медленный тест» в проекте нет; тесты настоящих данных идут ~1 с (кэш `rynok`), при отсутствии файлов — skip.
