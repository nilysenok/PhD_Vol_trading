# Повтор GREEN и отдельный provenance RED

11.12.2026. Только синтетика, root GREEN GO, один CPU последовательно.
Реальных моделей/рынка44:0. Source12 exact до/после12OK,
FILES05ceaaec90b8e3986d93fe9cc497a764a120c4d21382d4c5199631c5eb10592d.
Снимок source12_after_green_red.json. ROOT/production не менялись.

Root после peer разрешил pair API adaptation: arithmetic exact только
на доступных парах; future/current-strict и NaT требуют ValueError.
Dec17/18 наJan20 по-прежнемуTrue; unit-boundary oracle не изменён.
Файл unit_contract SHAf9a1723737b673f9f453c883fda260418fb0166accbd7176fdcfa79cd1cd99a0.
Две прежние разрешённые fixture адаптации описаны FIXTURE_ADAPTATION.md.
Первоначальные failures не переписаны.

Команды как GREEN_ATTEMPT1, но basetemp green2_public/green2_contract/
unit_original2; полный список тестовых файлов и selector неизменны.
Для original применяется только точный deferred-node deselection:
`-k 'not test_fullcopy_open_svod_itog_and_check_without_ROOTwrites'`.

| Набор | pytest exit | Результат |
|---|---|---|
| Те же четыре public RED |0|4passed,1.66s|
| UNITcontract/oracle/ledger |0|29passed,1.54s|
| Original новый44 |0|121passed,1deselected,20.26s|

Логи SHA:
- green2_public.log 623261138b28be0f733b9a8bcbe3b0d216e3c94485a9c3d0d0f5810f97b64d17
- green2_contract.log 8d7687f755bcaa12f187d21613ec9070f185ff375ba563c7bc736799932cb50a
- green2_original_without_deferred.log 7fc11a49a2378ef6e39db0fb166d5466207bf7abc3c463d59e392ff36f1e94b1

Полный canonical/fullcopy G6 остаётся OPEN до настоящей integration44.
Эти результаты не являются научным допуском44 и не закрывают provenance gap.

## Отдельный targeted RED до source fix

После GREEN, тем же frozen source12, выполнена отдельная команда:

UNIT44_SOURCE=/tmp/trend44_impl/scripts/trend python3 -m pytest
/tmp/test44/test_trend_cel44_manifest_collision.py -q
--basetemp=/tmp/test44_manifest_red_tmp

pytest exit1:7failed,1.59s. Все семь именно assertion inputSHA collision,
без import/runtime errors. Existing development_ledger44 успешно создал
два независимых context с одним изменённым полем и одинаковым sourceSHA.
В каждом случае inputSHA56886c3d08dbd932da5f833fe423adf71fe3a8e4bca58417028a9a7e431cbd90
не изменился для ref_idx/ref_own/mk.cal/bar.cal/fown/fmkt/mk.rate.
Report RF остаётся неизменным при отдельной mutation market-effective RF.

Test SHAf0b174682c29ef7b1f3560f2e9ccbdbeaf2e1574d90f45735c38cbfc63b7c1a6;
log manifest_collision_red.log SHAda58460cc977872adbbeabf3a7c5c1eb16c522023657562acdce17ae0e615cc6.
Measured RED передан root/автору ДО sourcefix. Tests/expected не ослаблялись.
Полный JSONL/14manifest след сохранён в basetemp. Следующий GREEN только
после нового sourcefreeze и отдельного GO parent.
