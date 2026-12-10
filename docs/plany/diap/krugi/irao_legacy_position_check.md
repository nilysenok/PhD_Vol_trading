# IRAO: проверка позиций18центров и legacyконтролей

Контрольное чтение11.12.2026 00:37:06+0300,по date.

Результат: carry через смену единицы есть у8из18центров.
В шести сохранённых legacyконтролях carry нет.
Это точечная проверка готовых R-артефактов,
без пересчёта стратегий, прибыли или Шарпа.
Исходники, данные и прежние JSON не менялись.

Граница: последний старый бар18.12.2014 18:30,
первый новый20.01.2015 10:10. Только IRAO.
x_old — позиция с открытия последнего старого бара,
x_new — позиция ПОСЛЕ исполнения на первом новом open.
x_new=0 НЕ означает отсутствие сквозной позиции:
рост цены до нового open несёт предыдущая x_old.

```
набор  центр/контроль    x_old x_new carry
C100   S5-1                  0     0 нет
C100   S5-2                  0     0 нет
C100   S5-3                  0     0 нет
C100   S6-1                  0     0 нет
C100   S6-2                  1     0 да
C100   S6-3                  1     0 да
C100   control_S5            0     0 нет
C100   control_S6            0     0 нет
C101   S5-1                  0     0 нет
C101   S5-2                  0     0 нет
C101   S5-3                  1     1 да
C101   S6-1                  1     0 да
C101   S6-2                  1     0 да
C101   S6-3                  0     0 нет
C101   control_S5            0     0 нет
C101   control_S6            0     0 нет
C102   S5-1                  0     0 нет
C102   S5-2                  1     0 да
C102   S5-3                  1     0 да
C102   S6-1                  0     0 нет
C102   S6-2                  1     0 да
C102   S6-3                  0     0 нет
C102   control_S5            0     0 нет
C102   control_S6            0     0 нет
```

## Подтверждающие исполненные серии

Сохранённые сделки сверены без чтения результата сделки,
цен покупки/продажи, net и прочих финансовых показателей.

C100 S6-2:

- 2014-12-18 13:30:00 → 2015-01-20 10:10:00, вес1.

C100 S6-3:

- 2014-12-18 11:40:00 → 2015-01-20 10:10:00, вес1.

C101 S5-3:

- 2014-12-18 11:10:00 → 2015-01-20 10:30:00, вес1.

C101 S6-1:

- 2014-12-18 15:10:00 → 2015-01-20 10:10:00, вес1.

C101 S6-2:

- 2014-12-18 13:00:00 → 2015-01-20 10:10:00, вес1.

C102 S5-2:

- 2014-12-18 18:00:00 → 2015-01-20 10:10:00, вес1.

C102 S5-3:

- 2014-12-18 18:00:00 → 2015-01-20 10:10:00, вес1.

C102 S6-2:

- 2014-12-16 14:40:00 → 2015-01-20 10:10:00, вес1.

C100/C101: взяты две точные строкиIRAOpозиций
из *_events.parquet; обе строки присутствуют у всех12.
Прежняя поза не угадывалась по срезу2015.
Шесть legacyконтролей проверены по полным сделкам:
первый вход IRAO уS5 —22.09.2014,уS6 —17.10.2014,
поэтому2014год не был отрезан из подтверждающего журнала.
В портфеле контрольная поза — сумма весов активных
компонентных сделок; все длинные. На обеих границах0.

C102: ledger содержит изменения, не каждый бар.
Позиция на границе — x последнего исполнения не позже
границы. Проверены начальный old_x=0, первое исполнение
до18.12.2014 и непрерывность old_x[i]=x[i−1].
У трёх carry-кампаний есть также точная сделка через
границу; в первом новом исполнении old_x=1,x=0,cap.
У S5-1/S6-1/S6-3 последний выход до остановки оставил0,
между последним старым и первым новым барами входов нет.

## Экономический скоп

Для восьми центров финансовый срез R2015 получен
при ненулевой симуляционной позиции, созданной в2014.
Сквозной unit-gap входит в исходный барный денежный ряд.
Отбрасывание финансовых дат2014 не обнуляет эту позицию.
Численное независимое воспроизведение остаётся верным
для сырого входа; экономическую доходность на единой
корпоративной единице оно этим не подтверждает.
Это история моделирования, не сведения о реальных ордерах.

Для остальных10центров и шести контролей доказано
только отсутствие именно этого сквозного carry.
Это не аудит всех корпоративных событий, признаков,
будущих обучающих меток или всех периодов истории.
Сквозные ATR/Q0/уровни около консолидации здесь
не проверялись; новые Sharpe/доходы не вычислялись.
C103real2014=0 не исправляет старые прогоны задним числом.

## Точные источники и SHA256

C100: data/run/diap_c100_author_02/;
C101: data/run/diap_c101_author_01/;
C102: каталогипоattempt_id в data/run/diap_c102/.
Для первых двух SHA сверены с result.json/output_sha256;
для C102 — с соответствующим c102_artifacts/<id>.json.
Все проверки SHA совпали. Ни один V-файл не читался.
Чтение parquet проецировало только идентификатор,
timestamp/позицию либоvhod/vyhod/ves/storona.
Для ledger —timestamp,old_x,x; фильтр<=30.12.2021.
При чтении events использовались ровно две датыграницы.

Ниже перечень точных путей и полных SHA (это метаданные,
не таблица сравнительных результатов):

- data/run/diap_c100_author_02/result.json
  SHA256: 13ee06aad71e87ab4f893177939e6794b0da5a91855970a4737090c30db9b75f

- data/run/diap_c100_author_02/S5-1_events.parquet
  SHA256: 2218645a4e50d898781995a494351d857d9db7b459497b4ef66cb0af9b8a791a

- data/run/diap_c100_author_02/S5-1_sdelki.parquet
  SHA256: 8a9f6e415cdfeff731de7d132962e34225dad5afda0ee4776de0d4c4a3832a1e

- data/run/diap_c100_author_02/S5-2_events.parquet
  SHA256: 4b7297d9a15650e5544e8d2a9cf880e51a153963bdfe5a8491576d66106702f4

- data/run/diap_c100_author_02/S5-2_sdelki.parquet
  SHA256: 0f39cc016535235e1642afe980247b1af5234fe925843aa29b4a1a5da6786451

- data/run/diap_c100_author_02/S5-3_events.parquet
  SHA256: c5ed9ddcb9125935989b5f767b6b14bc2a281f8a35775834b20f1a211bf7bd70

- data/run/diap_c100_author_02/S5-3_sdelki.parquet
  SHA256: 5d1996ef17aef54bd8400ac5e4fdd81e6b171e8ff7620cc14cd8c8880f17e097

- data/run/diap_c100_author_02/S6-1_events.parquet
  SHA256: 9303debe1188a3874865283daa331279d85badf2e492989a34476be6975c4d39

- data/run/diap_c100_author_02/S6-1_sdelki.parquet
  SHA256: c51a18a261c1b8b03c8e72e6cb293ec3661e919c3c626ed3729a42802cbc8a0f

- data/run/diap_c100_author_02/S6-2_events.parquet
  SHA256: fc140cbf93d0e8db43e9b6ba6a9b4f9e738a306d1dc389ecfb814c25202a5ed2

- data/run/diap_c100_author_02/S6-2_sdelki.parquet
  SHA256: 79d8ff96e977fb8cb5fc9b71c0016fd2d3049ee7d82cf192240dc1366cd3caba

- data/run/diap_c100_author_02/S6-3_events.parquet
  SHA256: 417608fd32f2fe05c2a4ea4b3b1f7924d38455f810f5306cc73827758e9800a4

- data/run/diap_c100_author_02/S6-3_sdelki.parquet
  SHA256: 00a0a783c768cb04307056cacb8c344e265dd3fb4464a365ee1d6ec36de8a83c

- data/run/diap_c100_author_02/control_S5_sdelki.parquet
  SHA256: 4dc8f830ef0f0ce782b846d65124d4fbecd7387802c3084410bef60ca21e68a8

- data/run/diap_c100_author_02/control_S6_sdelki.parquet
  SHA256: a0aff036b4b32ea8fd0ed563f41f0e29aab860f59695bd02495ababc9e406481

- data/run/diap_c101_author_01/result.json
  SHA256: 74549ef1ef592996d7ac04c78c031d18d528788d59b3f8c5a95066724c8e4805

- data/run/diap_c101_author_01/S5-1_events.parquet
  SHA256: 64a6e0065e228da9b54768262d510d61fd486f5a948defd05b4944147df60614

- data/run/diap_c101_author_01/S5-1_sdelki.parquet
  SHA256: e31f8f7d03247d18b5e18e17f52fd046e3710a746fc0541c7ca987bd976e9abb

- data/run/diap_c101_author_01/S5-2_events.parquet
  SHA256: 997bc2239ec9a21d81021924b623fd209bd24a31af5c47800ef1ee59fd3be549

- data/run/diap_c101_author_01/S5-2_sdelki.parquet
  SHA256: ffe53cf5bc505aac1a1d7a4eac29e4a7e05c4ba832705e1a1280b9cbee8e42a4

- data/run/diap_c101_author_01/S5-3_events.parquet
  SHA256: 1a7923793c8cc3229a596ceff50b0ac119d6aaf2fa23b59e5aaf11c46c47979d

- data/run/diap_c101_author_01/S5-3_sdelki.parquet
  SHA256: 4e34169287abcf9ec059bc5c4b9ce504e9f31417856fca17aecc18bc3b7a855f

- data/run/diap_c101_author_01/S6-1_events.parquet
  SHA256: a952c974d56173b5ed3e54f7a4eaf31f65b97c6f67cdd7992c0de8d032505c22

- data/run/diap_c101_author_01/S6-1_sdelki.parquet
  SHA256: 4e55be9fe71923d1088f73e8bb92435c5c6d3b0a95cee314727a6d08740b4a96

- data/run/diap_c101_author_01/S6-2_events.parquet
  SHA256: 4a574925e1720db4830d5a8b7d97ff38b653920e46d75e7e8ab846b9b55c18ad

- data/run/diap_c101_author_01/S6-2_sdelki.parquet
  SHA256: 288dbe01a1d9aba0350778e08e1e48e6d2b34483b4d8df33255046487e10498d

- data/run/diap_c101_author_01/S6-3_events.parquet
  SHA256: 23b7197ca68215641adf2beea3d6f20138064c2d5573126c06544f473a271c3c

- data/run/diap_c101_author_01/S6-3_sdelki.parquet
  SHA256: 30d15e26ad7746198373860dd018876193b638e69efb2d08d2653fc1b197497f

- data/run/diap_c101_author_01/control_S5_sdelki.parquet
  SHA256: 4dc8f830ef0f0ce782b846d65124d4fbecd7387802c3084410bef60ca21e68a8

- data/run/diap_c101_author_01/control_S6_sdelki.parquet
  SHA256: a0aff036b4b32ea8fd0ed563f41f0e29aab860f59695bd02495ababc9e406481

- docs/plany/diap/krugi/c102_artifacts/2200bdf638854fb6abc9ad53332bed7a.json
  SHA256: 6e815f688f7d2e869afec954f71a21e8b090f58da24a32db4cb10497d62e03f8

- /Users/nilysenok/Developer/PhD_Vol_trading_gl3v_diap/data/run/diap_c102/2200bdf638854fb6abc9ad53332bed7a/sdelki.parquet
  SHA256: 4dc8f830ef0f0ce782b846d65124d4fbecd7387802c3084410bef60ca21e68a8

- docs/plany/diap/krugi/c102_artifacts/49f4cdb4a19940d0bd6ba26e3b29a727.json
  SHA256: 06d23db0c8785ab555258396f394ef5d8ad620057cc1fb67b61bbe8ca73b3e2e

- /Users/nilysenok/Developer/PhD_Vol_trading_gl3v_diap/data/run/diap_c102/49f4cdb4a19940d0bd6ba26e3b29a727/sdelki.parquet
  SHA256: 86f5c80d89c29b4394f7542c888de066874dc228860452d3eb63707f1a195094

- /Users/nilysenok/Developer/PhD_Vol_trading_gl3v_diap/data/run/diap_c102/49f4cdb4a19940d0bd6ba26e3b29a727/ledger.parquet
  SHA256: 51e8b9c8f6ce32fb4900972a8936cf6054d0b70606b1ecbe323edb7e1558cd8e

- docs/plany/diap/krugi/c102_artifacts/92c2324ad21540fe9bbd2f6c408e2fd1.json
  SHA256: 5714f5ed13f4840050e10da20e7f9e7a92b0c4d18e775565ea3c0f5a359d1d56

- /Users/nilysenok/Developer/PhD_Vol_trading_gl3v_diap/data/run/diap_c102/92c2324ad21540fe9bbd2f6c408e2fd1/sdelki.parquet
  SHA256: 3954d3501f577085f9f22ebfcc250f1f0185750bacfbe5715da5800cda496db2

- /Users/nilysenok/Developer/PhD_Vol_trading_gl3v_diap/data/run/diap_c102/92c2324ad21540fe9bbd2f6c408e2fd1/ledger.parquet
  SHA256: 8e05f2cfb22269b859daf2f809214c332f219b658e418ee1c1d29d5971735369

- docs/plany/diap/krugi/c102_artifacts/a569d3b728ac4e2d8c31965cf7b83faf.json
  SHA256: b126324ab3aa2f1d49dadb16f91e6e04f982e8b3d72310c546b0db720b631154

- /Users/nilysenok/Developer/PhD_Vol_trading_gl3v_diap/data/run/diap_c102/a569d3b728ac4e2d8c31965cf7b83faf/sdelki.parquet
  SHA256: a232713bca57335b376efe74196f3fb610775c0f4582a244205681554d7cfc2a

- /Users/nilysenok/Developer/PhD_Vol_trading_gl3v_diap/data/run/diap_c102/a569d3b728ac4e2d8c31965cf7b83faf/ledger.parquet
  SHA256: 179c3fdc2e0745d8643561df6c6b34851d42319f64798a8738afe9591f316c79

- docs/plany/diap/krugi/c102_artifacts/ad5a4ec98857418dbf0b2385cbc145f7.json
  SHA256: f0c3a338c85ef134536f386da40f462ae151ee7e2c270b8063b98deae06ad2cd

- /Users/nilysenok/Developer/PhD_Vol_trading_gl3v_diap/data/run/diap_c102/ad5a4ec98857418dbf0b2385cbc145f7/sdelki.parquet
  SHA256: a0aff036b4b32ea8fd0ed563f41f0e29aab860f59695bd02495ababc9e406481

- docs/plany/diap/krugi/c102_artifacts/b3932644688542ab81b345cd26e35d12.json
  SHA256: e6878b1668425355f1287cff812877a6cd54ca221d676a486ccc5f9acffd9ebe

- /Users/nilysenok/Developer/PhD_Vol_trading_gl3v_diap/data/run/diap_c102/b3932644688542ab81b345cd26e35d12/sdelki.parquet
  SHA256: 0d36c0c05e04ea549b02296c4def058117146acfd19c039b1af35543fd6da176

- /Users/nilysenok/Developer/PhD_Vol_trading_gl3v_diap/data/run/diap_c102/b3932644688542ab81b345cd26e35d12/ledger.parquet
  SHA256: f03b4f52adec78ff74f5d4977fe9b1e8a7e8c5ed68251172355cdb6b0c9c9097

- docs/plany/diap/krugi/c102_artifacts/b86f0980c7834cb9ae10fb76ee5cb1f6.json
  SHA256: dd6f4752c175d9a1864ced85fb5b00bafdf2d271d31996db6f6931f8a000d7f1

- /Users/nilysenok/Developer/PhD_Vol_trading_gl3v_diap/data/run/diap_c102/b86f0980c7834cb9ae10fb76ee5cb1f6/sdelki.parquet
  SHA256: 24c66e2424e08ce9e13a61cdac29a15517bc016f16ae66373fd9a710a9a67b50

- /Users/nilysenok/Developer/PhD_Vol_trading_gl3v_diap/data/run/diap_c102/b86f0980c7834cb9ae10fb76ee5cb1f6/ledger.parquet
  SHA256: d03fd718395437b75ccc9e534636971db988b0a8a7ab4781c0128c27392300db

- docs/plany/diap/krugi/c102_artifacts/fc7e651b70394767b248370bd620a399.json
  SHA256: e1e18128090a92232390edd72511d20586cf0759a2efc8851d0001d688a960b7

- /Users/nilysenok/Developer/PhD_Vol_trading_gl3v_diap/data/run/diap_c102/fc7e651b70394767b248370bd620a399/sdelki.parquet
  SHA256: ebb43c1f3505de81444992648135136e7d5177701384a6e2a9e2eb4c4ea91d8a

- /Users/nilysenok/Developer/PhD_Vol_trading_gl3v_diap/data/run/diap_c102/fc7e651b70394767b248370bd620a399/ledger.parquet
  SHA256: 3e3fdc64afc0b41f86c60dfbc2e7915b5853847f39cb07145ad05daa92299491

## Воспроизведение без стратегии

Для events: pd.read_parquet(path,columns=['ticker',
'vremya','poz'],filters=[('ticker','=','IRAO'),
('vremya','in',[Timestamp('2014-12-18 18:30'),
Timestamp('2015-01-20 10:10')])]).
Для ledger: толькоIRAO иtimestamp<=30.12.2021;
отсортировать исполнения, проверить непрерывность old_x/x,
взять последнее x не позже каждой из двух границ.
Для контрольных сделок: суммировать ves при
vhod<=t и(vyhod>t либоvyhod отсутствует).
Для подтверждающей сквозной серии: vhod<=old,
vyhod>=new (либоотсутствует). Не суммироватьrezultat.
Сопоставить SHA файлов с указанными manifest.
Подсчёт carry — проверка сохранённых позиций,
не новая конфигурация и не просмотр V.
