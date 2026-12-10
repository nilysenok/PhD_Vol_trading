# Fixed replay 18: автор реализации

Область: только новая реализация и prepare. История запрещена
до frozen JSON commit, synthetic PASS и разрешения parent.
Старые источники, тесты, результаты и raw данные не менять.

## G1 — Все 18 полных frozen описаний
CHECK: `python3 docs/plany/diap/krugi/unit_replay_reproduce.py --prepare`
EXPECT: 18 distinct descriptors, source/card/action SHA verified; no market reads.
EVIDENCE: exit0 PREPARE PASS; 18 centres/18 distinct IDs; 35 source SHA;
historical_calls0; descriptorSHA d9ba07f9f1fd4ac1979202d832289a0b559065c8d2e3e24ac80343d1c942b680.

## G2 — Синтаксис и размер кода
CHECK: `python3 docs/plany/diap/krugi/unit_replay_reproduce.py --prepare`
EXPECT: каждый файл <=500 строк; функция <=60 строк; compile PASS.
EVIDENCE: prepare exit0 включает compile/AST всех четырёх новых
файлов; каждый файл <=500, каждая функция <=60, PASS.

## G3 — Независимая синтетика
CHECK: `python3 -m pytest tests/diap/test_unit_replay_adapter.py -q`
EXPECT: PASS; тесты отдельного checker, без рынка.
EVIDENCE: финальный собственный повтор exit0,105 passed in2.38s.
Checker: author binding18центров, prefix/future18, fresh2015,
child W5/netting/cut, durable START/outcomes/output guard,
negative control/goal metadata, реальные мутации.
До финала два новых synthetic-fixture требовали дополнения
под right_mark/goal_csv: у одного был market={}, у другого
mockedcontract без goal_csv. Checker дополнил фикстуры;
автор тесты не менял. Ошибочных исторических вызовов не было.

## G4 — Исторический запуск отдельно разрешён
CHECK: ручной: frozen JSON закоммичен, parent повторил синтетику и разрешил историю.
EXPECT: до разрешения ноль вызовов рынка/контролей/fit.
EVIDENCE: parent разрешил первый author run после личных105PASS
и preparePASS; implementation/finalJSON commit87301a010,
исходная предзапись6a096e5e7. Разрешены ровно20callbacks,
normalized-real2015-STANDARD, без новых точек и V.

## G5 — Единственный полный author RUN завершён
CHECK: `python3 docs/plany/diap/krugi/unit_replay_reproduce.py --run --out data/run/diap_unit_replay_author_01`
EXPECT: 18 фиксированных центров+2контроля,20SUCCESS, exit0.
EVIDENCE: exit0, PID44615/session65863 завершены; run_id
028c35b5519242059f2f359034fb7d09. outcomes.jsonl содержит
20START/20SUCCESS,0ERROR/INTERRUPTED,20уникальныхattempt_id.
Рынок/правила повторно после этого не считались.

## G6 — Saved-only артефакты и учёт
CHECK: `python3 docs/plany/diap/krugi/unit_replay_reproduce.py --verify-artifacts data/run/diap_unit_replay_author_01`
EXPECT: ARTIFACT PASS20 без вычисления истории.
EVIDENCE: встроенный CHECK и один отдельный saved-only CHECK:
exit0, `ARTIFACT PASS: 20 evaluations; no historical computation`.
Saved-only сверка CSV/outcomes:20уникальных author вызовов,
по10в cel/prosmotry_unit_replay_C100_102_S5.csv/S6.csv;
все20attempt_id CSV точно равны множествуSTART данногоrun_id.
START+SUCCESS не считаются двумя просмотрами.
Метка CSV fixed-rule replay — диагностические повторы,
не новые гипотезы; независимые вызовы будут отдельными строками.

RUN output: data/run/diap_unit_replay_author_01/result.json,
SHAee84adae2c18473587784e4d6c784b531b564e8601ec9f689761e14212abf04c.
Отчёт report.md рядом, таблицы<=60знаков.
Ниодин из18центров не прошёл первичные условия на author счёте;
это ещё не независимый итог. Соседи/настройки/V не запускались.
Пара отбора,39открытий иOOSкруга8 не переопределены.
git diff --exit-code87301a010 по4source, frozenJSON,
c103_units/actionfacts иgoalCSV — exit0; во время RUN не менялись.
Авторские гейты закрыты6/6; полный independent replay ещё ждёт
своего разрешения/гейта у checker, не объявлен выполненным здесь.

## Исправление metadata до истории

Сверка с JSON commit793292787 выявляет шесть изменений rule-label,
а не четыре: четыре неточности нашёл checker; ещё две подписи
уточнены автором при перечитывании фактических функций.
Формулы, аргументы,18ID,parameter,entrypoint/execution не менялись.
Все ранее записанные source SHA остались побайтно прежними.
Старый snapshot сохранён в git, история до/после уточнения0.

- C100:S5-1 volume_blocks_R1 → volume_blocks_R3.
  Факт: signals(b,name,10) вызывает volume_blocks(part,R3,Q0/10).
- C100:S5-3 prior_profile_first_cross →
  prior_profile_R1_crosses_actual_entry_quota.
  Факт: signals(b,name,10) возвращает crossed(close,R1) с profile;
  ограничитель первого фактического входа находится в execute.
- C100:S6-1 split_day_VWAP → volume_weighted_median_reclaim.
  Факт: signals(b,name,0.1) вызывает median_signal(part,ATR,0.1).
- C100:S6-3 split_volume_VWAP_first_cross →
  bull_bear_VWAP_first_cross. Дополнительное уточнение автора:
  signals(b,name,0.1) вызывает split_signal по close>open/close<open.
- C101:S6-1 VWAP_efficiency → cumulative_VWAP_support_area.
  Дополнительное уточнение автора: vwap_features накапливает
  clip((close-VWAP)/ATR,-1,1)*volume/Q0; threshold0.02.
- C101:S6-3 VWAP_price_impact → clipped_third_moment.
  Факт: vwap_features считает volume-weighted residual**3
  после clip[-1,1], threshold0.005, не оценку impact-регрессии.

CHECK: JSON diff793292787 показывает только rule в18центрах;
все прежние source SHA совпали. Фактический вывод exit0:
`All previous source SHA unchanged; parameters, entrypoint,
execution and18IDs identical`.

## Контроли и цели до истории

Контроли теперь полностью normalizovat(size1); prepare требует
exact accepted S5/1401,S6/355 и отдельный controls_sha256.
Это закрывает найденный checker validation gap, без смены политик.
CHECK normalizovat(controls793292787)==controls_current: exit0 PASS.
controlsSHA cebdabe8efb04f2555629335b4d3f717437ad572768fae0877a0d1642b3a19d1.

Goal CSV: docs/plany/diap/celi_chestnyj.csv,
SHA2894f1c38f34879663a720825b007f9523a9b150dfe0c4df1411608a70fe65e0.
Все12значений сохранены в frozen JSON и runtime provenance.
Четыре цели S5:1.28/1.8/-1.9/57.8; S6:2.06/3.7/-4.7/61.4.
Справочные S5:1.1/0.74; S6:3.1/2.0. CSV не менялся.
prepare проверяет и SHA, и exact P.celi().
