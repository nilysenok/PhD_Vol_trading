# Л81: границы реализации и независимых проверок48

Круг47 полностью закрыт коммитом 17227d1e08eccb29edaada66dbdf894aabf34c8a.
Публикация48 ещё не разрешает исходники: они не начаты до отдельного source GO. Родитель один владеет ROOT/переносом/коммитом.

Автор /tmp/trend48_impl: шесть новых модулей:
- cel_grid48.py: P48, точные24 имени, raw,2×2/degree2 и каталог; top3,
  старые quality-флаги очищены, исходные C02/B60 descriptors зафиксированы.
- cel_sel48.py: material A cash/rotate, новая SMA-фаза и finite RSI-фаза;
  native-book affine в объявленном порядке, phase/mf/unit до allocation;
  positions без финансового M, фактические веса/причины и обе книги.
- cel_select48.py: original17, календарь, половины/next/admitted,
  oldfloor51.882352941176464, полный K/У6/actualcap48, reserves/NONE.
- cel_run48.py: source/input fingerprints, ledger48, один native sink,
  finite Wide доeval/save/completed, actualNsuccess/typedblocked/all8,
  book-aware stats/sidecar. Старые R32 singlebook stats не выдаются за новые.
- cel_doc48.py: saved-only отчёт, обе книги/union/phase/weight/fees/unit,
  строгая загрузка bool/finite/physical proof UNKNOWN K; таблицы≤60.
- cel_cmd48.py: unchanged controls6, measuredoldfloor и C02 comparison,
  append только реальные Nsuccess, physical ledger/census/outcome validation,
  saved doc/check и новая book-aware схема без ослабления старых проверок.

Пять узких подключений: cel_bd.py,cel_cmdlate.py,cel_sel25.py,
cel_vorota.py,cel_wrt.py. Только routing/catalogue48/доказанный новыйcap;
не менять старые branches за пределами проверяемого узкого diff.
Каждый файл≤500строк, before/after SHA/PLAN/GATES/FILES до счёта.
Если нужны технические helpers для границы500, сначала отдельная явная
ownership-запись родителя ДО счёта; никаких скрытых правок source47.

Не менять unit44.1, teacher/S37, M.bar_series, R13, divbook, RF, старые
scale helpers/целевые определения/старые тесты. B60 компонент — точный
старый dse60q50, без нового окна/порога и без переопределения исходной фазы.
Новая unit-refusal причина MA/RSI exit признаётся только с actualneededness
provenance; общий ValueError/NaN/cap/sink/pin остаётся abort.

У всех48 по две книги с одним месячным top3, каждая≤3, union≤3.
Нельзя переносить union6 календарного47A, записывать фиктивный maxn или
изменятьtop/17/3 по наблюдённой занятости. Stat отдельно показывает размер
каждой книги, native суммы, real effective p/pp и single monetary path.

Независимые тесты /tmp/trend48_tests первыми фиксируют свои oracle/fixtures
и SHA до чтения producerAPI/implementation. Старые tests не менять;
измеренный RED→GREEN и настоящий fullcopy послеactual48 обязательны.
Независимый численный /tmp/trend48_admit: свои состояния/деньги/метрики,
saved-аудит realrows и воспроизведение каждого actual unitblocked по
bounded inputs. Старые независимые доказанные money ancestors можно
сохранить с явными SHA; producer не передаёт ему финансовую реализацию.

Runtime отдельной роли послеAPI/source peer; реальные source/input freeze
и каждый model stage GO отдельно. Автор не сертифицирует свой результат
как независимый. Никаких фактических PASS/чисел тестов заранее не обещать.
