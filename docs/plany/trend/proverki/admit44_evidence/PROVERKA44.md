# Независимый допуск разработки44

Статус: положительный допуск разработки только названного G44C; parent
повтор завершился exit0 иresult byte-exact. Это не разрешение открытия и
не результат2022–2026.
ROOT/производственный source44/реестр/ворота не менялись аудитором.

Кандидат: S4-H4-p40-m3-L-f0+ltce63q75+mf100e50+hDN50+ch126a63wpa504p50top3wS50+dv.
Own full17 simulator написан отдельно, без production signals/allocator/
bar_series/metric helpers. Переиспользованы доказанные независимые формулы
P38/P122/P43. Разрешены только общие data-only D/D3/DIV loaders.

RUN3 terminal exit0, лог run3.log. result.json
SHA2519775e6b70223a124e811e925892ca657e22bc7ef8a9db1a2e869080c0a2d5.
Parent session43400exit0: parent_result.json имеет тот жеSHA2519775e…,
parent_run.log byte-exact run3.log. Четыре source файла и463pins immutable
до/после обоих запусков; PINS94cbdcb9….

Собственный пересчёт кандидата и saved daily совпали: P/G/Gnext/E/M/scale
разность0, комиссия максимум8.673617379884035e-19. Сумма весов на собственной
баровой сетке≤1, максимум1. Direct author intrabar artifact отсутствует:
прямое сравнение выполнено для saved daily; собственные intrabar weights
и денежные unit guards проверены независимо, отдельный authorweight exact
не заявляется.

```text
Показатель             G44C, разработка
Шарп весь                     1.068
Шарп 2015–2018                1.022
Шарп 2019–2021                1.200
Шарп next                     1.075
Доходность кал., %           21.465
Просадка средняя17, %       -17.019
Дней+ mean17, %              52.600
Дней+ active, %              52.600
Экспозиция, %                55.771
```

Показаны исходный mean17 (неактивная бумага0) и legacyactive рядом. Floor
прежней S4x51.882352941176464; новая основаC02=52.570588… только comparison,
не новый floor. Полные individual/without<30days/годовые данные в JSON.

Все24saved ряда пересчитаны по агрегатам: whole/halves/next Sharpe,
orig17/active/доходность/просадка; граф2×2/K, строгий eligibility иdv-only
выбор воспроизведены. ОтрицательныеA/B ипрочиеC — saved-only проверка,
НЕ собственный full17 barsim для24вариантов. Исторический У6 для первого
выбранногоC:101distinctdevelopmenttrace из122neutralnum/s4metadata,
ни одного simultaneous overlap/corr≥.99. Данные результатов ворот не читались.

Порча будущего после2018-06-01/2020-06-01 и внутридневного суффикса
2020-06-02: все прежние P/G/Gnext/C/E/M иstateweights префиксы разность0.
Исходный загруженный market после опытов immutable. Ни новых вариантов,
ни данных2022+, ни heldout не открывали.

Source guards: raw Arrow строго<2021-12-31 ДОI/O, boundedframe hashes
совпали с принятым43precount. Пять source stat tuples до/после загрузки
совпали; bounded cashbook reconstructed independently иdigest совпал.
Corporate metadata не нормализовались: ранее принятый условный provider
contract иизвестная IRAOboundary соблюдаются двумя unit masks, phase latch
иeffective p/pp cash refusal. Это не новая внешняя сертификация полноты/
непрерывности источников; source stats покрывают loading interval, затем
вся in-memorymarket fingerprint и463pins проверяются до конца аудита.

История отказов не скрыта:
- Run1 STOP доownsim/У6: missing intermediate%.10g при expectedcalendar
  projection. Saved-only cause, scalarRED→узкийprojectionfix→GREEN;
  rawret252/cash/стратегия неизменны. Толькоret_k дополнительно exact10g token,
  остальные EPS1e-8 неизменны. Parent иpeer повторили доrun2.
- Run2 STOP доownsim: лишнийscale requirement вhistoricalreader. Metadata
  scan всех101files нашёл только2схемы7/8columns, все5U6fields присутствуют.
  После RED введён отдельный strict5projection толькодляУ6; current44 reader
  byte-exact strict, scale не выдумывался.13GREEN+peer+parent доrun3.

Отдельные harness safety RED/GREEN outputexclusiveTMP/bytecode/NaTupper/
acceptedcashbook также сохранены. Эти исправления относятся к независимому
аудитору ине меняли производственные24модели. Canonical integration/fullpytest
иоткрытие123 требуют отдельных решений root. После обоих terminal результатов
parent отдельно обновил прежний публичныйITOG3 документ; это не происходило
внутри замороженного аудита и не меняло источник/данные научного44run.
