# Независимая проверка43 — допуск B по разработке

**Допускается только кандидат G43B ove20q50+dv по разработке.**
Имя: `S4-H4-p40-m3-L-f0+ove20q50+mf100e50+hDN50+ch126a63top3wS50+dv`.
Это не разрешение новых ворот. ROOT43 integration/fullpytest и отдельный
parent пропуск остаются необходимыми до любого2022+ расчёта.

Гейты закрыты7из7; доказательство — proverka43_result.json и run_retry1.log,
standalone checker exit0. Все новые коды/отчёт/результаты только TMP.

## Полный независимый симулятор

Собственные ST40 простое ATR×3/H4, H1DN50, AND-entry/OR-hold,
soft mf100e50 с памятью исходного входа, monthly ch126+a63 top3,
absolute63 над накопленной ставкой, раздел капитала между сигналами
с cap50%. СВОЙ overlap20 между соседними дневными диапазонами,
пересечение/охватывающий интервал, flat=1, полные20 переходов.
Решение ≤.50 берётся по завершённому собственному дню до начала
ИСХОДНОЙ фазы; отказанная фаза не оживает, исходный mf-multiplier
не пересоздаётся. WPA в этой стратегии отсутствует.

Переиспользован ранее независимо проверенный P38/P122 base/core,
а не реализация автора43. Используются только старые D/D3/DIV data
loaders/cash book. Авторские signal/selector/M/strategy/execution helpers
не вызываются. Own reconstruction строит оба исполнения/all17 с нуля.

```
Показатель                 свой       metadata
Шарп полный              1.286         1.286
Шарп2015–2018            1.100         1.100
Шарп2019–2021            1.687         1.687
Шарп next                1.294         1.294
Доходность кал,%       26.33261589   26.33261589
Просадка mean17,%       -19.43411765 -19.43411765
Дней+ orig17,%           52.62941176  52.62941176
```

Orig17=active=диагностика без<30:52.62941176470588. Все17 активны,
нет бумаги с менее30 днями позиции. Номинальный legacy scale17/3
проверен; фактическая максимальная сумма весов на баре1.0, без плеча.
Ставка Шарпа — exact train effective-rate источник, не gate kr_diss.
Полноточные значения/перечень по бумагам находятся в JSON.

Own P/G/Gnext/E/M/scale против saved dailyseries: максимальная ошибка0;
cost8.673617379884035e-19 от порядка суммирования. Максимум ошибки
ниже1e-11; никаких tolerance/check изменений в science коде не было.
Own full/обе halves/next Sharpe совпали штатно до3знаков.

## Все24 и выбор

24 имени/порядок/num2530…2553, direct rectangular2×2 графы,
степень2, K=(self+2edges)/3, исходная мера и оба suffix проверены
своим кодом. Orig17/active/без<30 получены из saved P/G/C по всем24,
не из author eligible. Максимум sidecar/registry расхождения
4.705881906374998e-9, формат сохранения legacy10digits.
Control измерен из saved S4x:51.882352941176464, SHA совпал.
G43A/C нет кандидатов; у них independently measured orig17 ниже
контроля. У B75% точное совпадение P/G/C с основой, допуск отклонён.
Raw12 остаются reference, не основные кандидаты.

До У6 B-order по K/tie/Sh/num: ove20q50, затем ove10q50.
У этих descriptor complexity одинакова; K оба.0020283975659229816,
первый выше по development Sharpe1.286 против1.152. Резерв не нужен.

У6 выполнено по saved DEVELOPMENT против ВСЕХ101 различных S4 из
122 реальных opening metadata, включая opening122. Читались только
num/s4 metadata, gate return series не читались. Пять старых exd
взяты из заранее восстановленной разработки≤2021. Пропущенных имён0.
Блокирующих near-duplicates common≥.99 И corr≥.99:0.
Ближайшая основа120 common.97544080604534/corr.9573997328967009;
с opening122 common.9438839848675914/corr.8688503512389234.

## Причинность и границы

Два опыта2018-06-01/2020-06-01 одновременно портили после даты
raw D/H1/H4 OHLC, cash D×2, будущую ставку до.9 и индекс×1.5.
Полный собственный симулятор17 повторён. Prefix P/G/Gnext/C/E/M и
баровые weights имеют максимальную ошибку0 в обоих опытах.
Исходный market fingerprint до/после неизменён.

Все raw3frame SHA совпадают с принятым parent data-only precount;
Arrow H1 datetime/rate date/IMOEX begin <2021-12-31 до загрузки.
Каждый saved train read также имеет Arrow date<2021-12-31.
Реальных2022+ баров, heldout или новых ворот не читалось/не открывалось.

## Provenance и первая остановка

Run1 остановлен fail-closed на CEL_KARTOCHKA pin: после успешных
стадий43 parent выполнил doc-only6004b9ae1 поверх4bc3ee561.
До остановки были прочитаны saved24 и historical train для У6;
raw market/own model simulator ещё НЕ запускались.

Parent явно разрешил ровно5 committed doc deltas: M CEL_KARTOCHKA,
PEREDACHA,ZHURNAL; A GATES44 и L77. Retry1 проверяет старые3 doc pins
через git show4bc и текущие exact committed6004 bytes отдельно.
Scientific/source/input/control/gate/registry guards не исключались.
Историческая карточка43SHA564e2e… и CAP43=121 не переопределены.
Все401 input/source pins проверены до/после; current docs exact6004.
Подробные исторические/current SHA представлены в JSON.

TMP prefix2529→2553 точен, ровно24 новых trials. Canonical ROOT
остаётся2529, numbered openings122. Новый реестр не перенесён в ROOT.
Независимые повторные симуляции/контроли/порча — те же параметры,
не новые scientific trials и не новые открытия.

## Ограничения и воспроизведение

Полностью own barsim выполнен только для финального eligible dv B20.
У остальных23 свои orig17/K/criteria, но Sharpe/DD/ret ещё metadata;
все отрицательные основные A/C независимо отвергнуты по orig17 floor.
Это development допуск, не утверждение о вневыборочной надёжности.
Полный source43 в ROOT и его общий pytest перед реальными воротами pending.

```sh
python3 /tmp/trend43_review/proverka43.py /tmp/proverka43_parent_result.json > /tmp/proverka43_parent.log 2>&1
```

Код: proverka43.py, saved43.py, own43_core.py, own43_metrics.py;
каждый≤500строк. Parent должен повторить checker сам. Финальные SHA
source/result/report/гейтов — MANIFEST.json. Чужие изменения не коммитились.

## Подтверждение повтора parent

Parent выполнил указанную standalone-команду до переноса source43,
exit0 (session42290). Прочитан /tmp/proverka43_parent.log: selected B20,
401sources, P/G/Gnext/E/M/scale diff0, cost8.673617379884035e-19.
Parent /tmp/proverka43_parent_result.json BYTE-EXACT к результату reviewer:
SHA6a56d2ea2cffd6dbfd7e0e082f0317c756d85ee17db6fb0825f0de5775348e75.
Подтверждение добавлено только в этот отчёт; численный JSON и четыре
source checker не менялись, дополнительных численных запусков не было.
Это завершает parent repeat перед переносом; gate43 всё ещё не разрешён.
