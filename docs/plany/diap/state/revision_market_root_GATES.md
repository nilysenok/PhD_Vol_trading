# Д-212. Сверка публикаций A и B

G1 CHECK заданные роли, полные ledger и SHA, код и общий
generated. Равенство каждой строки, отрицательные проверки.
G2 CHECK отдельная фиксация A, две роли. Только после
полного PASS выводы и свёртки по имеющимся таблицам.
G3 CHECK отдельная фиксация B, обе роли, сравнение и журнал.
G4 CHECK аналитика, альтернативные объяснения и запрет
переноса недостижимых оценок в новые механики.

G1 промежуточный. Две derive A на общем books(), расхождение
не выше 1,11e−16. Проверки схем, знаков, сумм и дублей,
имён единиц, SHA, свёрток и отказа записи поверх существующего.
При отладке на синтетике исправлены разрешение пути /tmp,
учёт цензуры и обращение по имени last. Лично python3 -m pytest
-q tests/diap/test_revision_market_verify.py — 13 PASS за 10,82 с.
Сверены SHA автора и свёрток. SHA256 verify 0de7a3ae11d2,
test 81c8a9b67616. Для B пока только авторская reconcile.
Нужны freeze независимого reader и повтор общей матрицы.

Промежуточный общий прогон на 9e6b3a65e.
python3 -B -m pytest -p no:cacheprovider -q $(git ls-files 'tests/diap/test_revision*.py')
366 PASS 17,64 с. Включены 01 и 02 ранних схем. Не включает
ещё незакреплённый reader второй стороны и не заменяет финальный
прогон. До допуска A независимый критик выявил четыре замечания
к ca5710ab4. Требуются проверка dtypes, math.log и math.fsum,
запрет скрытого усечения календаря ставки, причины false в ref.
Сохранение C128 через CompactViews совместимо. Во втором reader
выявлено ensure_ascii=False вместо True, нужен отдельный witness.
Для G3 добавить связи B с A по журналам и SHA, проверку O/U
на тех же ключах и запрет чисел для недоступных пар.

Промежуточный 138 PASS за 30,10 с не принят за freeze,
изменились run/io и тест. После четырёх исправлений и witness
кириллицы личный повтор до и после SHA без изменений
python3 -B -m pytest -q tests/diap/test_revision_market*.py tests/diap/test_revision_{stats_bridge,joint_market}.py --tb=short
139 PASS за 29,87 с. SHA ниже.
```text
e287943758681e19162cdbd81708f492e8fff794620dac6ebf0ee158d961e743  docs/plany/diap/krugi/revision_market_author.py
ee607f508e52191aca43c7efefd94d4c5425fe7d58b1e888d786933d117b3443  docs/plany/diap/krugi/revision_market_author_book.py
407b84832d215204d540215163748e3dbd73ce3663208fb8f6a6fba108ca6607  docs/plany/diap/krugi/revision_market_author_io.py
2c67a363cfda227a3f8e22f4c531ff239a8860eba9b15af1b166ebac136cc37b  docs/plany/diap/krugi/revision_market_check.py
21d022dd59e702bf006ccee391949cf1da9ce9fce48e57ca9b83957f647a0996  docs/plany/diap/krugi/revision_market_check_core.py
337bde1d42bdd843f82417c06e0ab0d91dec2d78f4772e38ac533c9a872d1c4e  docs/plany/diap/krugi/revision_market_check_fixtures.py
a040938c11646154c87f1e6bf0041e48bf8597580e67b6bb13d46f14812e7fb1  docs/plany/diap/krugi/revision_market_check_io.py
099122ca1690465d80c6ea4a9b59d69bdbe2a1decbb2334b8cabe4c30d9c88bb  docs/plany/diap/krugi/revision_market_check_labels.py
ea2e91ab4057bbbe1e286a5d68d6ff34a1b44f28aa6720cbd53fa516b83c7870  docs/plany/diap/krugi/revision_market_check_pairs.py
a166e0f30c84538837a4d8d83545e795802aee5909100d9e23ce0fc0c20ab145  docs/plany/diap/krugi/revision_market_check_paths.py
8d2b7e33e1bac9a0cf2771f762aace693935ebdd87603305f89c710b44ce1113  docs/plany/diap/krugi/revision_market_check_reader.py
96474159979c88d0cf126f284f656913eb1c5551c0f0f6dbbb2f74d0191c80ff  docs/plany/diap/krugi/revision_market_check_reader_fixtures.py
68adbec49d5910dd59217ef9c1fbb62750aa84b8f8904cee16eab2438bb855e3  docs/plany/diap/krugi/revision_market_check_run.py
8b483565339634a745edda0dbda15faf2de91f12d85aaab9e19e2c82a87bde53  docs/plany/diap/krugi/revision_market_check_signals.py
bd833c1538371b22eccfe7412c7b102efd534fdfb4d51426bff7f01eb4c93ae1  docs/plany/diap/krugi/revision_market_slices.py
0de7a3ae11d2d49e45f6768a71e1036a940c4faa275ddc357bc0c247ddb73c2c  docs/plany/diap/krugi/revision_market_verify.py
dfb82fb85678d38b43fe046994e03acafea96b4542f8810673c19b0eda8cade5  tests/diap/test_revision_market_author.py
31cda005ed03bece9a317dc5a3fdb00e948f336599c975f2370d52789ca1448d  tests/diap/test_revision_market_check.py
112ddcdd4166e64b63534d0fba033b2866c8511bb0aa3a5be2adfc9dd2996f2c  tests/diap/test_revision_market_slices.py
81c8a9b676160d4bb152a194bd7c0eb689d4467cdef722644fad229b6e93a2d3  tests/diap/test_revision_market_verify.py
```
Вспомогательные проверки B на сгенерированных книгах
python3 -m pytest -q tests/diap/test_revision_counter_{verify,slices}.py
31 PASS за 3,35 с. Условие двойной проверки B сохраняется.

Внештатный author synthetic 103851065fc1 содержит единственную
единицу run и пустые inputs. Полный verifier ожидаемо отверг
его по units. Для generated только сравнение таблиц по их SHA с
fb9b310f7b9a на восьми таблицах даёт максимум 4,34e−19.
Штатная передача проверена test_publication_handoff и test_slices.
У реальных публикаций требуется полный журнал, без исключений.

G1 PASS. Независимый proof SHA256 2c93a9be9ea2bb867094927b4e71250d1b17a9b71a95b2533fbaa30ddafe4745
лично проверен check_freeze, 12 привязок кода, независимые 50 PASS.
Всем №1–4 замечаниям соответствуют проверки. Подтверждена
идентичность 20 SHA предыдущего root CHECK.

G2 решение дирижёра Д-212 после фиксации в git. Только A по
560921bd2, ровно по одному проходу каждой стороны с нулями
торговых вызовов. Без обмена до двух SUCCESS. Затем write A
и только при PASS проверка по кварталам и годам, slices по обеим
публикациям, сводка J/L/P и отчёт. B пока запрещён.
```sh
python3 -B docs/plany/diap/krugi/revision_market_author.py --approved D212_MARKET_A --out docs/plany/diap/state/revision_market_author_01
python3 -B docs/plany/diap/krugi/revision_market_check_run.py --allow-live --out docs/plany/diap/state/revision_market_check_01 --source-proof docs/plany/diap/state/revision_market_check_freeze.json
```

Результат 75c91e5bc. У автора exit 0. У проверяющего ошибка
соответствия событий и решений C124:REF118-S5, остальные 11
прерваны. См. c5fe63ebe. Независимый исследователь и критик
подтвердили причину по c124_independent_actor.py и c118_independent_source.py.
В c116_independent_execution.py и c128_independent_actor.py
решения прогрева обязательны. Критика 02 принята до кода.
У раннего формата route проверять на NIGHT, время сигнала 17:50,
у последующих проверять bar решений и заявок, связь с тикером,
отдельное поле open_bar. Запрещены пропуски решений в R.

До B2 обнаружена и независимо подтверждена ошибка о знаменателе
Sharpe. Действует REVISION_COUNTER_B_SCALE.md. В revision_space.md
уточнены пределы утверждения о корреляции, старые решения сохранены.
G2. Версия 02. Промежуточный прогон 174 PASS за 52,36 с,
после добавления полного переноса 50 регрессий на 02 повторно
python3 -B -m pytest -q tests/diap/test_revision_market*.py tests/diap/test_revision_{stats_bridge,stats_bridge02,joint_market}.py --tb=short
224 PASS за 64,66 с. Воспроизведён отказ версии 01 и совпадение
всех таблиц на синтетике с прогревом. SHA до/после неизменны.
```text
407b84832d215204d540215163748e3dbd73ce3663208fb8f6a6fba108ca6607  docs/plany/diap/krugi/revision_market_author_io.py
7f320cc2790dc481460f948e3bfc7db78b14e570655637af2438c12683fd4748  docs/plany/diap/krugi/revision_market_check02.py
2c00ec05b7f1123807fc69a1cc0b31b0db9fbea501833dc7b1ea2ab2d535b6c1  docs/plany/diap/krugi/revision_market_check02_fixtures.py
d66de842e8c9c5aae339e4e7b8d04e2e42f64119e351bbf8fe8dfde367776e08  docs/plany/diap/krugi/revision_market_check02_run.py
879945e07a0ceb2678189acb8f51a94f4df20162c02980d367ebcf8dc08f8cd7  docs/plany/diap/krugi/revision_market_check02_signals.py
21d022dd59e702bf006ccee391949cf1da9ce9fce48e57ca9b83957f647a0996  docs/plany/diap/krugi/revision_market_check_core.py
a166e0f30c84538837a4d8d83545e795802aee5909100d9e23ce0fc0c20ab145  docs/plany/diap/krugi/revision_market_check_paths.py
bd833c1538371b22eccfe7412c7b102efd534fdfb4d51426bff7f01eb4c93ae1  docs/plany/diap/krugi/revision_market_slices.py
5306cd346d4dfa7fab51e21b91b142a289374596f17cbb4dd623991cd2a9152e  tests/diap/test_revision_market_check02.py
d0f90b0c74792e45f341dcc7594b1a997f55ea2f32772828b844f8dc7de4f90d  tests/diap/test_revision_market_check02_legacy.py
52e5e623a73e2d30cd0094653105d46d88e3dbc72c9d9b9462fb6d5002bc5eff  tests/diap/test_revision_market_warm.py
27583b7f930b92fb4e066bb6524797e1f8d9fdc19b04f502dc4194c3d5eb2733  docs/plany/diap/krugi/revision_stats_bridge02.py
a97209a2e5507ba453aa0a8517b02cfa4c40f82d0539da1f00e6e86971fd6c5c  tests/diap/test_revision_stats_bridge02.py
```

Проверены check_freeze c345cc82e3fd, 18 файлов, 68 PASS.
Синтетические публикации independent 01 и 02 совпали точно.
GO дирижёра после фиксации только по c5fe63ebe. Независимый
проход 02 один раз. После двух SUCCESS write и при PASS
свёртки, bridge02 и J/L/P. Авторский 01 без повторов. B закрыт.
python3 -B docs/plany/diap/krugi/revision_market_check02_run.py --allow-live --out docs/plany/diap/state/revision_market_check_02 --source-proof docs/plany/diap/state/revision_market_check02_freeze.json

G2 PASS. Оба процесса завершились с кодом 0. Проверены 17 единиц
на каждую успешную роль, SHA манифестов и 8 таблиц, итог в
revision_market_compare_01.json SHA256 a749ba98357b8b7bc960c06bc0252f1ed1b19e2e08479181ea77bd66986f4219.
Все дискретные значения совпали. Максимум отклонения 2,585e−16.
У C128 в обеих ролях различны байтовые SHA dni,rate,trades,
best5_selected относительно C124. Подмена REF исключена.
Недоступны четыре пары для B. Это не доказательство различия денег.

Срезы revision_market_slices_01 SUCCESS, сверены обе роли.
Журнал SHA d3af256080dca7a463fe0abedf8a1b7ce81bc6e2a144a79ceb843581be7830f3.
bridge02 SUCCESS. 4×192 сравнения в общей части, максимум
1,388e−17. Кварталы проверены между ролями A, отсутствуют в F.
HTML fc884cf13ab32436f2932c25f1d00858d4d1155d00a7f12ac5670d1e47366cbf.

Проверен B check_freeze d58e4016a4c5, 25 файлов, 27 PASS.
Generated publication 877d80c57cfb прошла publication и reconcile.

G3. Промежуточный 87 PASS за 27,61 с. После последней правки
reader и теста выполнен личный python3 -B -m pytest -q tests/diap/test_revision_counter*.py tests/diap/test_revision_market_author.py --tb=short
89 PASS за 30,00 с, хэши до/после совпали. На общем generated
обе derive и все свёртки совпали точно.
```text
e8e942e9b2101be965ead85907362a24cf34152efd2bac943c56646ff7caff79  docs/plany/diap/krugi/revision_counter_author.py
946e55681b2983ab81e205c42dabb35fee2e5f0a56e36000cc9277c7bf6811ce  docs/plany/diap/krugi/revision_counter_check.py
57d328b90389e46f1aa0f3b19e3024d545e5d7aab9bdd6d1db49b8eb385d720c  docs/plany/diap/krugi/revision_counter_check_io.py
36d5f2646a0c29b82343ed85b3fcbb7650b94d0e0b05cfb4dd41dd0d28fef3b6  docs/plany/diap/krugi/revision_counter_check_money.py
eba5360566161ed379a96574aa99539aea59b533633fd443d8742fab94d31185  docs/plany/diap/krugi/revision_counter_check_rank.py
89dc21ef8af178a9c7a6e3fdfbb9e16183270fd7599767ad1b093b46e53a44a6  docs/plany/diap/krugi/revision_counter_check_reader.py
4e9e832e1d1e145116a475eaf1d57b39365cbcaef69a30578f8addee3a1b9a49  docs/plany/diap/krugi/revision_counter_check_run.py
318a6e265f226eba5ac72733cee5f1232a4d73796a06f5fadbbded41d85814fe  docs/plany/diap/krugi/revision_counter_slices.py
c082f1aeab7bc0fd51aa31f3412ab41ce141170ebfc9b4ab4bab5be0bd294acd  docs/plany/diap/krugi/revision_counter_verify.py
9d1672bf2605c9c031bc7b7206818571da5292a01154af38bf31a928fa68b9c1  tests/diap/test_revision_counter_check.py
e9e9b9719f56174f40dab563762753eb03dbb00faee14486505d153bb385f61a  tests/diap/test_revision_counter_slices.py
0c80ed5ae8adf626e7bcfba548477aed711c83aaede6cd913a7ceed39e625c62  tests/diap/test_revision_counter_verify.py
```

Дирижёр разрешает только по одному диагностическому проходу B
после фиксации, 36 единиц и 12 пар на сторону, четыре недоступны.
По протоколу 560921bd2 с поправкой a0153d504 и после c072859c1.
Затем сравнение всех публикаций и свёртки по обоим выходам.
Все оценки с будущим недостижимы, новых торговых путей нет.
```sh
python3 -B docs/plany/diap/krugi/revision_counter_author.py --approved D212_COUNTER_B --source docs/plany/diap/state/revision_market_author_01 --pin 5cda4299e6583d09bb1c51780cdd3a6a439e75857eb831b332d62d1d82b85cb7 --comparison docs/plany/diap/state/revision_market_compare_01.json --compare_sha a749ba98357b8b7bc960c06bc0252f1ed1b19e2e08479181ea77bd66986f4219 --out docs/plany/diap/state/revision_counter_author_01
python3 -B docs/plany/diap/krugi/revision_counter_check_run.py --allow-live --source-proof docs/plany/diap/state/revision_counter_check_freeze.json --market-A docs/plany/diap/state/revision_market_check_02 --market-A-sha 3438d4e322e00685a6aff3f0b341345a2175c4b6c9832858334c90f197be4f7e --market-A-compare docs/plany/diap/state/revision_market_compare_01.json --market-A-compare-sha a749ba98357b8b7bc960c06bc0252f1ed1b19e2e08479181ea77bd66986f4219 --out docs/plany/diap/state/revision_counter_check_01
```

G3 PASS 65c2dc9d6. Два запуска с 53 START и 53 SUCCESS у каждого.
Восемь доступных пар, у четырёх статус unavailable. Проверено
по 9350 строк O и U, 36 S, 129 V, 12 W, 96 C. Дельта 0 кроме C
(6,94e−18). revision_counter_compare_01.json SHA 8e4a5ee3e29b7507fc17b64bdf27d74543ce1e6d2376855b6cf99e0db7eddf39.
Журнал двух свёрток B SHA 10ed417dee11ed0479a1f366a29ce7d3fd5bad8d8b26eb899ccd654165738c38.
В собственной заметке check GATES повторялся первоначальный
вывод о Sharpe. Исправлен по a0153d504, формулы не менялись.
G4 CHECK единицы и подписи для таблиц B, проверка SHA и nested
до форматирования. Только сохранённые значения, без исходников цен.

G4 PASS. Публикация таблиц через revision_counter_tables.py,
оба SHA сверены. Не смешивать описательную таблицу V пар B
с запрещённым периодом валидации. Служебные каталоги этой
диагностики не являются попытками новых стратегий.
