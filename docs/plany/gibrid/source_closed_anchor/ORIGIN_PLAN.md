# План проверки origin-universe K14_QUARTER

1. S01 читать только date,ticker с фильтром 2014–2018, без whole-file hash.
2. Независимый календарь: union дат S01 × фиксированные 17 имён. Личный
   date/ticker календарь также сохранить для аудита текущих session gaps.
3. Проверить rows обеих архивных ветвей на 2015Q1–2016 и 2018 по одним
   date/ticker/anchor/n_train/rannij/t_max/tp_max/shema/prichina.
4. Без source anchor статус NO_SOURCE_ANCHOR; отсутствующий ключ после
   старта якоря — STOP, не provider NA и не carry/fallback.
5. Квалифицировать число известных fit metadata и явные malo_par,
   не выдавая metadata за независимый численный availability proof.
6. Отдельный feature-clock guard: har.py использует RV_t/J_t. До bars
   утром t эти inputs не доказаны; current RV не читать. Никаких fit.

Прогнозные числа/текущие и будущие RV/таргеты запрещены. Даже grid PASS
не меняет quarter-vs-annual identity=false и forecast admission=false.
