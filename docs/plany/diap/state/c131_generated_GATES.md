# C131 generated fixture CHECK

До кода записаны G1–G4. Только generated cash/positive, API demo(kind),
17 бумаг, 2014–2021. Чужие новые вычисления, архивы, исторические
данные, CLI/heavy и commit запрещены. Контракты: C131_PIPELINE,
c131_api, C131 FINAL, revision_time_contract/resolution.

- G1 PASS: demo(kind) возвращает full,standard,original,descriptors.
  Оба literal descriptor разрешены root отдельным сообщением;
  JSON проверяется exact SHA перед decode, реестр не читается.
- G2 PASS: cash/positive, 17 бумаг, 95 наблюдаемых дат (25 warm,
  по10 в каждом2015–2021), 54 M10/дата, 87210 raw bars на рынок.
  Все OHLCV конечны, положительные цены/объём, валидная геометрия,
  уникальная naive сетка, собственные копии рынков и полные rates.
  Сохранены четыре обычных производных raw поля normalize.
- G3 PASS: восемь полных прошлых окон на каждом target14:00;
  T/LEFT/RIGHT/OLD расходятся в обоих направлениях, BASE допускает
  anchor при отказе T. Во всех семи годах напрямую проверены ATR
  и действительная скидка, отсутствие более ранней скидки, open
  покупки/продажи, вечерний положительный signed-volume A и18:20.
  Cash не имеет скидки или crossing witness. Это свойства входа,
  не доказательство завершения торговых callback другой роли.
- G4 PASS: личный fixture-only CHECK 12 PASS за2.35с.

```sh
python3 -m pytest tests/diap/test_c131_generated.py -q
```

Freeze SHA256:

```text
56f3f9f32138ad788a9fd9b6490371c1b9863f4ac90eb5c80b2e1a98d420d947  krugi/c131_generated.py
9250c25db0b894c3d548e128fc94331e7160e0389465871d831d5baf57716f0c  tests/diap/test_c131_generated.py
0205b070e2dafff65868fd876640c17fa2360c0be0e726ef1ae1af4f2e2c6207  krugi/c131_generated_descriptors.json
```

Использованы только прежние чистые synthetic rates/normalize и
public market enrichment, без вызова E.poschitat. Новые авторские
и независимые вычислители не импортировались. Full proof, реальная
приёмка обеих ролей, хранение и любая история этим не закрыты.
