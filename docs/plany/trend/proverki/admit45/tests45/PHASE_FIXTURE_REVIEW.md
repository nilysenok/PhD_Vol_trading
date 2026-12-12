# Исправление сигнатур трёх test doubles

Первый parent synthetic run: 6 failed, 109 passed, 1 deselected,
12.89s; лог parent_first.log SHA
61f5acc9a7f5b0659e48c026249c68a7feffe99cce57cd67887b1cbcf568a4ea.
Все шесть падений — TypeError до behavioral assertions:
пять параметров test_exact_threshold_predicate_and_base_zero и
test_unit_allow_is_not_position_and_phase_latches_until_original_zero.

Публичные сигнатуры cel_sel45:
tail_concentration(close,w,return_valid=None),
overlap_feature(high,low,w,pair_valid=None).
daily_flags45 корректно передаёт пары позиционно третьим/четвёртым
аргументом. Мои lambda принимали только два/три positional и **kw,
что не соответствует объявленному positional-or-keyword API.
Вызов overlap в C ещё не достигался из-за более раннего tail TypeError;
его заглушка имеет тот же дефект, исправлена одновременно.

Изменены только три строки test_trend_cel45_phase_shadow.py:

```diff
-lambda c,w,**kw:np.full(len(c),tq)
+lambda c,w,return_valid=None:np.full(len(c),tq)
-lambda h,l,w,**kw:np.full(len(h),y/100)
+lambda h,l,w,pair_valid=None:np.full(len(h),y/100)
-lambda c,w,**kw:np.zeros(len(c))
+lambda c,w,return_valid=None:np.zeros(len(c))
```

Это контролируемые признаки для изолированной проверки точного порога
и unit phase latch: численные результаты заглушек прежние. Реальная
маска common phase units не подменяется. Все thresholds, expected states,
параметры, assertions и шесть тестовых случаев сохранены. Catch-all *args
не добавлен. Production45, oracle45 и fixtures45 не менялись.

До правки сохранён before_fixturefix_phase_shadow.py SHA
61d84cd4dbc628ad19b57bacd62f783e82c9621e1dd570675c9ac47e3226dc8b;
это также исходный файл before_api/. После правки SHA
87eb0b2de13e02a64c1a9f14d6285a12bc12d591cb8df3913f927f9d6c7e3ecd.
Новых тестовых запусков мной не было: сначала peer review и parent GO.
Deferred genuine-dev fullcopy остаётся OPEN, не удалён и не ослаблен.
