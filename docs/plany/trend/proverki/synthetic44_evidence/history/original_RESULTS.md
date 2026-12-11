# Передача synthetic44 — полный новый набор пока НЕ зелёный

Незакрыто: один fullcopy integration node отложен parent до настоящей44
интеграции с development rows; реального count44 нет и его не разрешали. Отдельно
unit-boundary amendment требуется ДО любых реальных моделей44.

Root synthetic GO: четыре последовательные команды READY_COMMANDS.
Реальных market44/scientific count не запускалось. Parent разрешал
synthetic/legacycopy; source44 и ROOT не менялись.

1. RED old-control, session46346:exit1,1failed,2.10s.
   red_control.log: точно AssertionError wp_win0 вместо504 в probe C02.
   Это ожидаемый regression-red, не collection/импортная ошибка.
2. RED old-admission, session81875:exit1,10failed/5passed,2.08s.
   red_admission.log: все15 параметризаций выполнены. NaN/+inf по пяти
   полям silently eligible=True; -inf старый код уже отклоняет.
3. GREEN FINAL, session67876:exit0,16passed,2.05s. Те же assertions,
   те же nodeids, source два исправленных NEWмодуля. Лог green_regression.
4. Полный новый набор, session67186:exit1,121passed/1failed,
   102warnings,24.79s. Полный лог full_new.log. Ни skips, ни deselected.

Причина единственного fullcopy отказа: SV.cmd_svod→sign_rows→has_dev
не находит НОВОЕ44 имя в canonicalROOT43 development registry.
Fixture скопировал post-integration template43 до появления44devrows.
Это дефект моего тестового setup, не установленный production44 дефект.
Нельзя обходить has_dev/assertions или молча прочитать actual44рынок.
Нужен корректный isolated synthetic development setup либо отдельное
решение parent о фазе интеграционной проверки. Проверка не исключалась
и не объявлена pass. На момент этой передачи нового rerun не было.

## Позднейшее решение parent и targeted repeat

Parent разрешил один fixture-only targeted repeat. После явного TEMP
fake development ledger/series сводка/IT3/IT/IT2 прошли, но настоящий
CEL.check_saved увидел дополнительный fake44 каталог без canonical
ROOT43 registry row и дал IndexError. Session63655:exit1,1failed,
30.66s,полный лог fullcopy_fixture_retry.log. Это второй fixture gap.

Parent отклонил последующую идею переключения report/check namespaces
как иной end-to-end выход. Такой namespace-v2 НЕ исполнялся; сохранён
только snapshot `snapshots/pipeline_namespace_v2_NOT_RUN.py`, SHA
`7a5e640996c5221f4b2f2d0df90dd918508c1d62ddf04db33a3ff5f8d3f40ed0`.
Исходный test_trend_cel44_pipeline.py полностью восстановлен byte-exact:
SHA `24781a247a1b70e8e12db4df8fc8cab335281bad7d7db0929287a975de56b9d1`,
TEST_FILES.sha256 снова12OK. Ни skip, ни ослабления assertion не добавлено.
Этот один integration node DEFERRED по решению parent до настоящей44
интеграции с development rows; G7 нашихгейтов/интеграционныйrootгейт
остаётся OPEN и обязателен.121pass не называются полным green набором.
Полный canonical CHECK/fullcopy послеactual44 не отменён.

Все122 collected tests исполнились:121 прошёл, последний
fullcopy дошёл до сводки после двух TEMP synthetic открытий. Они не
меняют номерные ROOTворота. Полный source11 SHA до/после совпал с FINAL
FILES.json873b8e7b… и patch3a14b0e1…. Тесты/assertions во время четырёх
запусков не менялись; TEST_FILES.sha256 до запуска12OK.

Процессуальное отступление двух fixes до runtime-red сохранено:
before-fix snapshots восстановлены inverse статических правок; это
не доказательство исторического red ДО исправления. Но настоящий
позднейший red-old/green-fixed эксперимент теперь завершён.

Независимый oracle был написан/зафиксирован до чтения source44.
Статический unit-risk44 отдельный: UNIT_BOUNDARY44_STATIC.md.
Синтетические PASS не дают actual-data unit-admission.
Все восемь GATES пока не объявлены закрытыми: ожидается завершение
интеграционного setup/повтора и родительская перепроверка.
