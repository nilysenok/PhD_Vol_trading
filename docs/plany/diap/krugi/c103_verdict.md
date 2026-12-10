# C103 — независимый PASS пересчёта; все6центров отвергнуты

Шесть фиксированных центров самостоятельно рассчитаны и сверены
с автором. Позиции102alpha+34PRIMARYcontrol совпали поSHA
float64 little-endian. Основные6метрик, годы2015–21, R1/R2,
мера/отставания и без5%/count совпали: maxΔ7.1054273576e−15.
Четыре версии каждого контроля сверены отдельно; reference
child-tradeW5 не выдан за эквивалент aggregate-seriesW5.
Новых кандидатов/открытий из этих шести нет.

```
центр    Шарп       доход,%    DD,%       мера,%
S5-1     -0.0611    -0.0207    -0.4254     104.77
S5-2     -0.0755    -0.0277    -0.2033     105.90
S5-3     -4.1290    -5.8888   -47.0869    2378.26
S6-1     -0.2445    -0.1178   -10.6862     127.37
S6-2      0.0189     0.0150    -1.4468      99.60
S6-3     -1.0522    -1.0141   -12.8305     172.99
```

49синтетических тестов PASS6.62s до истории, затем49PASS
повторили parent и аудитор. Дополнения75ed07c84/0e365c88b
прочитаны; история началась только после explicit parent GO.
Код/card/actions/proof103 были frozen в RUN.

Own labels/features/OLS(Bernoulli)/events/execute/book/series
ranking независимы от автора. Общие зависимости: bounded
normalized loader/unit-view (проверен синтетикой) и P итоговые
формулы; для старых контролей E создаёт исходные legacy poz.
Cut/lift/book/series/ranking контролей собственные.

Saved-only trace дополнительно подтвердил все daily net/entry/
turnover/fee/exposure, events/labels и fit n/end/coefs:
max moneyΔ2.22045e−16; S6-1 266768validcoef rows,
maxcoefΔ5.71765e−15; S6-3 269568rows, maxcoefΔ8.77076e−15.
Строгий purge label_end<current_hour_start/fit_time проверен.
17бумаг не объединялись в одну модель.

Долговечные независимые доказательства:
`data/run/diap_c103_independent_01/` — source snapshots,
selected input/contract manifests, per-ticker events/fits/labels/
positions, daily tables, собственные метрики и controls.json.
`own_calculation_manifest.json` SHA
`d9491a2ec1e7648207430e3ea6be0b085ab54809af9de1d4c7e3488fc48e4210`.
`final_comparison.json` SHA
`77542ea2c512355375fafb7f8a7638bdfd0ad6f4f0facedbf903f87be587cdae`.
`trace_result.json` SHA
`06f953da1da338564512b85b4fa152b15cbab952c508c4f9fc41e58952b57777`.

Честно сохранены две технические остановки без потери расчётов:
1. Первый RUN exit1 только после полного собственного счёта:
   authorJSON ещё не опубликован. comparison_deferred.json;
   после публикации finalize.py сравнил saved evidence без рынка.
2. trace_check.py v1 ошибочно требовал label_end_max в собственном
   Bernoulli journal, где сохранялись n/p_hat. Старый скрипт/ошибка
   сохранены. trace_check_v2.py получил max из собственных saved
   labels с тем же strict cutoff/window60; стратегии не повторял.

Отдельно explicit parent разрешил BOOK-only диагностический
повтор шести frozen position sets: без signals/events/models/E.
Input/source/contract digests и102npy SHA тождественны первому
RUN. Новый output `data/run/diap_c103_book_journals_01/`;
per-bar gap/intrabar/div/fee/net, whole-series/ranks/best5 journals,
до/после daily tables,6START+6SUCCESS, exit0 PASS. Основные6
и W5/count подтверждены с atol1e−10. Это новый ограниченный
денежный повтор, НЕ artifact-only. В стандартных
`cel/prosmotry_c103_book_S5.csv`/`S6.csv` по3completed строки,
всего6в консервативномN; START/SUCCESS не дублируютCSV.

BOOK resultSHA
`75956e43b1529bc83690a69e2adcf76342ab45543ea4f9f628d38514c9cd4cfc`;
BOOK artifact_manifestSHA
`6d044d68cb33f60958db2a4c27ed5d3598d1fbf1e96d21db4610c9be648dba99`.
Его cheap preflight: ручная book/div/fee/series/rank синтетика,
existing-out до I/O, изменённый bounded input до book — PASS;
`data/run/diap_c103_book_preflight_01/result.json`.

Граница legacy: authorPRIMARYcontrols не сохранил собственных
полных arrays. Own34PRIMARYcontrol arrays+SHA, собственная
денежная книга и четыре daily views сохранены и совпали с
authorSHA/dni/metrics. Это explicit independent evidence,
не восстановленные незаявленные author arrays. Новых E-run
для AUXjournals контролей не делали. Их W5 самостоятельно
посчитан первым RUN; отдельный BOOK-journal supplement относится
только к6новым центрам. Reference использует child-tradeW5,
триcut-версии — aggregate nonzero-series. Разницу не скрываем.

КонтрольS5 размера1:
original-reference/cut/normalized-standard: Ш2.727312,
DD-3.256596%, мера71.39979%. PRIMARY: Ш2.745477,
DD-3.177723%, мера67.24860%. Binding — DD/цель1.9%;
дефицит дней11.1030%, Ш/доход не отстают. Мера10.8% иной
масштабированной пары неприменима к fixed control размера1.
Std1760дат/29910строк/25936нулевых net;
raw1765дат/29995строк/26018нулевых net. Fee/17
0.051067647 одинакова, net/17 0.210306809→0.210260604.
Unit/cut сами S5 не меняют; отличие — raw mark/frame.

Команды первоначального воспроизведения (НОВЫЙ out):
`python3 -m pytest tests/diap/test_c103_research.py -q`
`python3 docs/plany/diap/krugi/c103_independent.py --out data/run/NEW_C103_CHECK --author docs/plany/diap/krugi/c103_result.json`
BOOK-only повтор требует отдельного heavy-слота/учёта:
`python3 docs/plany/diap/krugi/c103_book_journals.py --own data/run/diap_c103_independent_01 --out data/run/NEW_C103_BOOK`
Существующие outputs не перезаписываются. Проверка не использует
2022+, не меняет engine/старые тесты/старые39/OOS/диссертацию.

Дополнение учёта по решению parent:8фактических собственных
callback первого RUN также вошли в консервативныйN:
`cel/prosmotry_c103_independent_S5.csv`/`S6.csv`, по4строки
(3центра+1контроль с4внутренними diagnostic views).
Stable IDs c103-own01-<ID>, собственныеR1/R2/main первого RUN;
не8новыхидей. Deferred comparison/trace не новый callback.
С BOOK6 всего14ownactualcalls учтены ровно по одному разу;
independent_accounting_addendum.json фиксируетCSV SHA.

Личный финальный read-only CHECK post-RUN verifier:
`python3 docs/plany/diap/krugi/c103_verify_saved.py --check`
exit0 PASS:8/8,60author/516peer/37sourceSHA,554919fitmetadata,
131BOOK+3traceSHA. Структурный review: нет E/events/models/
execution/signals/fit/raw-pricePnL/output writes. Boundedinputs
снова прочитаны только дляSHA/timestamps; это не полностью
market-free проверка. P/ST работают с saved dni/trades/reduced.
Missingattempt/output fail-closed, restoration нет.
