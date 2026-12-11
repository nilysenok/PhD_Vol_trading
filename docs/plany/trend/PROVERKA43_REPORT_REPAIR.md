# Круг43: исправлены только восемь строк отчёта

Причина stale CEL_KRUG43.md измерена: менялся только порядок ключей
dict в восьми строках `Reference43 provenance`. Значения dict и
все остальные байты отчёта совпали. Diff показывает 16 строк
удаления/добавления, независимый semantic proof — восемь замен.
Метрики, отбор, входные данные и торговые результаты не менялись.

Ошибка была в первоначальном артефакте isolated runtime_body.py:188:
после сохранения vol JSON с sort_keys=True отчёт строился с явными
in-memory selection/stats/control. Порядок dict отличался от JSON.
Штатный cel_cmd43.py:128–133 сохраняет входы и вызывает DOC.build(df);
canonical check вызывает тот же renderer из saved inputs. Дефекта
production source не установлено, source-fix не применялся.

Дирижёр заменил только восемь строк генерируемого отчёта штатным
saved-rendered содержимым. Исходный файл с SHA83a не был закоммичен;
его exact копия взята из исходного TMP43, а не восстановлена из git.
Научный код, production renderer/check, тесты, регистр и числа
при этом не исправлялись. Исторический runtime-body тоже не переписан;
future_harness diff в архиве — рекомендация будущему runner.

Диагностика до исправления включала три попытки:

```
Попытка  Результат             До чтения данных
1        import/cache fail    да
2        import/cache fail    да
3        saved-render exit0    нет, только saved
```

В первой не был задан TMP NUMBA_CACHE_DIR. Отдельного logfile
первого вызова нет: traceback оставался в tool result; сохранена
точная версия скрипта до изменения окружения. Во второй cache был
задан, но macOS разрешил /tmp как /private/tmp, а guard сравнивал
неразрешённый OUT. Сохранены before-resolve скрипт и run_retry1.log.
Path-guard proof подтвердил old=false/fixed=true; после OUT.resolve
третий saved-render завершился exit0 (run_retry2.log).

Последний прочитал только ticker-колонку сохранённого dev-ряда
дважды с Arrow date<2021-12-31 для прежнего dev_factor.
Models/raw-market/gate reads=0. В REPAIR_PROOF перечислены
86 защищённых SHA. Собственная проверка дирижёра verify-before
завершилась exit0 по его сообщению; отдельного её logfile нет,
новый запуск при оформлении акта не выполнялся.

Независимый semantic_proof.py и собственный повтор дирижёра exit0:
dict_values_exact=true, all_other_bytes_exact=true; мутации значения
cash_policy и строки вне provenance отвергнуты. Его 360 защищённых
source/numeric SHA — отдельный охват, не подмена набора из86.
Фактический [parent log](proverki/report43_repair/review/semantic_proof_parent.log)
сохранён. Проверяющий не импортировал научный renderer/модели.

SHA256 исходного незакоммиченного отчёта:
`83a24633fa2b4c73db57b9c8ed433e18d04a4e9f675bd8a7592bd024daae29e7`.
SHA256 исправленного root-отчёта и saved expected:
`1ca1ecc1e011651f3541d287c9289887a67d6723f082fb312c4ca4f3437502df`.
SHA256 независимого semantic JSON:
`ddccf351ef0831f57fc525440546750057853cd9b45ab2d0a77387ab12c30500`.

[COPY_MANIFEST.json](proverki/report43_repair/COPY_MANIFEST.json)
перечисляет20 exact evidence copies с исходными путями и SHA:
old/expected, diff/result/pathguard, три diagnostic snapshots,
два diagnostic лога, attempts/proof/patch/verifier/future-diff,
независимые gates/review/semantic script/JSON и parent log.
Все20 cmp завершились exit0, все20 архивных SHA совпали.
Numba cache не копировался; snapshot-скрипты не объявлены CLI.

Дополнено после терминального результата: retry CHECK session12169
завершён exit0, «ворота: открытий 122», OK; лог
`/tmp/trend43_parent_check_reportfix.log`. Повтор full-copy session97067
завершён exit0: 1 passed, 687 warnings in 161.27s; лог
`/tmp/trend43_parent_fullcopy_reportfix.log`. Это конкретные завершённые
повторы после исправления отчёта, а не итог всего набора тестов.
Открытий, новых моделей и чтения heldout при оформлении акта не было.
