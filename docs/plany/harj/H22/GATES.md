# GATES — проверка устойчивости HAR-J h22 `UPR8.HJ22.N1` (часть А карточки; 0 обучений), 04.12.2026

Команды — из корня копии `PhD_Vol_trading_gl3v_harj`. Автор и проверяющий не разделены: независимой проверки листа нет (гейты — проверка автора).

G1. Ц0: sha обоих рядов по манифесту, М17 full и dev, 39 488 строк, 17 бумаг, годы 2017–2025.
CHECK: `python3 -m pytest tests/test_gl3v_harj22_real.py -q -k "c0 or other_series"`
EXPECT: passed, rc 0
EVIDENCE: прогон всего файла `tests/test_gl3v_harj22_known.py tests/test_gl3v_harj22_real.py`: «23 passed in 9.72s», rc 0 (Ц0 и мутант «другой ряд / число» — `test_c0_sha_m17_rows_years`, `test_mutation_other_series_or_number_stops`)

G2. Известный ответ на синтетике: два усреднения по годам, LOTO (делитель 16), без года, окна, граница цели; детерминизм и ширина бутстрапа.
CHECK: `python3 -m models_v2.gl3v.harj22 --check-known`
EXPECT: «ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ», rc 0
EVIDENCE: «--check-known: ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ», rc 0

G3. Мутанты ловятся: блок 1 вместо 44, выборка бумаг вместо дат, «по годам» выдано за «по бумагам», делитель 17, не тот год, ≥ вместо >, другой seed.
CHECK: `python3 -m pytest tests/test_gl3v_harj22_known.py -q`
EXPECT: все passed, rc 0
EVIDENCE: «12 passed» (часть прогона «23 passed in 9.72s»), rc 0

G4. Числа выходов равны независимому пересчёту из ряда (без `common`), включая год 2019 из ряда.
CHECK: `python3 -m pytest tests/test_gl3v_harj22_real.py -q -k "independent or boot_outputs"`
EXPECT: passed, rc 0
EVIDENCE: часть «23 passed in 9.72s», rc 0

G5. `--check` пересобирает и сверяет, ничего не пишет; неизвестный флаг отказывает без записи; подмена числа или слова делает `--check` красным.
CHECK: `python3 -m models_v2.gl3v.harj22 --check`
EXPECT: «--check: ok (6 файлов совпали с пересборкой)», rc 0
EVIDENCE: «--check: ok (6 файлов совпали с пересборкой)», rc 0 (после правки текста 04.12: добавлен `H22_TOTALS.csv`); тесты `test_check_writes_nothing_and_unknown_flag_refuses`, `test_mutation_substituted_number_or_flipped_word_makes_check_red` — passed

G6. Изоляция: нет обучения, реестра и записи вне CLI; границы (цель, seed, B, блок, окна) равны карточке, sha карточки в шапке.
CHECK: `python3 -m pytest tests/test_gl3v_harj22_real.py -q -k "no_training or bounds"`
EXPECT: passed, rc 0
EVIDENCE: часть «23 passed in 9.72s», rc 0

G7. Первая строка `USTOYCHIVOST.md` — вывод «цель 0,900 выполнена по точке, запас 0,52 %; доля бутстрап-реплик с М17* ≤ 0,900 — 56,2 %», выведенный из чисел; условия потери цели — второй строкой.
CHECK: `head -1 docs/plany/harj/H22/USTOYCHIVOST.md`
EXPECT: «Вывод: цель 0,900 выполнена по точке (М17 full 0,8953, запас 0,52 %); доля бутстрап-реплик с М17* ≤ 0,900 — 56,2 %.»
EVIDENCE: «Вывод: цель 0,900 выполнена по точке (М17 full 0,8953, запас 0,52 %); доля бутстрап-реплик с М17* ≤ 0,900 — 56,2 %.»; тесты `test_first_line_is_derived_from_numbers`, `test_first_line_is_conclusion_with_numbers_from_data` — passed

G8. Правило обучения (замечание 1): текст раздела 7 — из `wf.split` режима `diss` (шаг Y учится на датах t < начала года Y − 1, для 2019 до 31.12.2017; год Y − 1 вне обучения; разрыв 1 полный год), ссылки `файл:строка` — поиском токена; в тексте нет литералов дат; боевой `t1s7.calc._model` обучает ровно на парах года t < Y − 1; мутанты «без разрыва» (код и текст) и «граница литералом» ловятся.
CHECK: `python3 -m pytest tests/test_gl3v_harj22_text.py -q -k "rule or refs or old_wrong"`
EXPECT: passed, rc 0
EVIDENCE: «38 passed in 12.91s» (весь набор `known + real + text`), rc 0; в отчёте строка «- Обучение и переоценка (режим `diss`, `common/wf.py:47-56` …)», старая формулировка «t⁺ ≤ 31.12.2018» отсутствует

G9. Три итога (замечание 2): М17 full 0,8953, среднее девяти годовых 0,9260 / 0,9258, пул всех строк 0,8953 (0,895305); итог таблицы 3.2 проекта 0,925768 на 39 236 строках (общие ключи семи рядов) против 0,9260 на 39 488 строках N1 — обе цифры с подписью; разница 0,0307 = Σ (1/9 − w_y)·пул_y (2022 +0,0399; 2025 −0,0178); вклады в М17 full: 2022 0,3815 (42,6 %), 2020 0,1175 (13,1 %); порог по году 0,8533…0,8655, совпадает с «цель теряется» по всем девяти годам; мутант «итог на ключах N1 выдан за число таблицы 3.2» ловится.
CHECK: `python3 -m pytest tests/test_gl3v_harj22_text.py -q -k "totals or weights or mutation_n1_keys or numbers_in_report"`
EXPECT: passed, rc 0
EVIDENCE: «38 passed in 12.91s» (весь набор), rc 0; числа пересчитаны независимо из сырого parquet (`test_weights_contributions_thresholds_equal_independent_recompute`)

G10. Год 2019 — одна величина (замечание 3): файл `T2019.HARJ.both.F13_h22.parquet` побитно равен строкам 2019 года ряда full (4284 строк; ключи, rv, f как int64-вид); отчёт говорит «одна величина … не является независимым подтверждением»; мутанты «один ulp», «перепутаны ключи», «короче» ловятся.
CHECK: `python3 -m pytest tests/test_gl3v_harj22_text.py -q -k "2019 or bitwise"`
EXPECT: passed, rc 0
EVIDENCE: «38 passed in 12.91s» (весь набор), rc 0

G11. Без оценочных слов: фразы «механика среднего», «свойство среднего», «двумя способами» удалены, заменены числами (вклады лет, порог, условие q_i < n·М17 − (n − 1)·цель = 0,8206).
CHECK: `grep -c "свойство среднего\|Механика среднего\|двумя способами" docs/plany/harj/H22/USTOYCHIVOST.md`
EXPECT: 0
EVIDENCE: тест `test_old_wrong_wording_is_gone` — passed (в составе «38 passed»)

Реестр гейтов: закрыто 11 из 11. ABANDON: нет. Не сделано по заданию: часть Б карточки (переоценка раз в 24 месяца). Не регистрировалось, N не менялось.
