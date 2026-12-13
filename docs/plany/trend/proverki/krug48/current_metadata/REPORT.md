# Metadata48: точный перенос доказательств без квадратичного поиска

Это изменение только проверки сохранённых доказательств. Денежные
параметры, модели и 24 native-ряда48 не пересчитывались; новых открытий нет.
После интеграции данных HEAD27cbc701f9b753fb219852b37697ea417f20047f
содержал реестр2673, фактических попыток2754 и открытий127. Цель остаётся7/8.

## История и область изменения

Первый денежный запуск и восстановление остаются историческими:
executed SOURCEce45 и MFb836 не переименованы в новую версию. Исходный
cel_resume48.py SHA df172e6b3f66471c773c6414eed91cc11ee51977a715e987261e02d870f2f3dc
сохранён в before_ce45/cel_resume48.py.txt. Старый private-path alias ведёт
к этим точным байтам; остальные11 файлов не изменены. CURRENT fixture
отделён от первоначального SOURCE12_FILES.json, который остаётся ce45.

CURRENT_FILES12 SHA5239eb203ab91a80fda20955854442416dafc27df3b6ca956b34489ee0c0c69c
меняет только metadata-helper cel_resume48.py:
b0bd4054d7dbc5f26fe0e1dc53e7c920646fcf9e2775ff312c965316f742b00c.
Состояния, деньги, цикл16 новых моделей, _composite и _pin AST сохранены.
Полные before/after и source peer — в CURRENT_META12_BINDING.json;
его SHA dbc6cf739a17d4d7b727e83825a00af7acc70ddb7e06ee621defc982e400ba87.

До реализации заморожены независимые FIRST8030ba5d… и peer38bfdd81…;
родительский source-only ACKbb8b73eb… разрешал только новый private SOURCE.
Их полные SHA находятся в уже сохранённом CURRENT_METADATA_FIRST_ACK.json.
Реализация нормализует ключи aliases один раз внутри локального контекста,
с проверкой стабильности key-binding при выходе. Каждый запрос и destination
resolve, каждый SHA и containment по-прежнему проверяются заново. Глобального
кэша, кэша содержимого/хешей и утекающего индекса нет. Предполагается
read-only namespace; постоянная мутация ключа/карты отвергается на границе,
обнаружение ABA не заявляется. One-hop и прежняя неоднозначность сохранены.

## Измеренные проверки

Сравнение выполнено на настоящем публичном validator с инертным физическим
metadata fixture, без stub validator и без финансовых моделей. Это не
измерение скорости денежной стратегии и не новое качество сигналов.

```
Показатель                          Факт
Aliases / pin units                206 / 305
Старый Path.resolve                123935
Новый Path.resolve                 2675
Линейный бюджет                    16608
Родитель: независимые проверки     27 PASS, 3.51 с
Source peer: свои metadata cases   8 PASS, 0.07 с
```

Старый saved CHECK session27930 остановлен SIGINT с exit130, не PASS;
его частичный результат не превращён в завершённую проверку. После
установки нового helper и точного переноса aliases actual saved CHECK
session97113 завершился exit0 за5.636с. M.bar_series, R13.wides13 и
R13.wides_on были DENY; список ошибок пуст. Денежных пересчётов0.
Сравнивать5.636с с exit130 как два завершённых замера нельзя.

Родитель подтвердил before/after SOURCE, 5 точных копий и2 alias-патча,
сохранение original ce fixture и остальных11 code bytes. Independent
source peer2e2d840e… подтверждает заявленную область. Durable receipts ниже
хранятся побайтно; прежние source/MF/ledger/native доказательства не стерты.

## Доказательства

- OLD_PUBLIC_MEASUREMENT.json — измеренный исходный metadata RED.
- INDEXED_MEASUREMENT_PARENT1.json — новый resolve budget.
- INDEXED27_PARENT_ACCEPTANCE.json — фактические27, exit0 и SOURCE5239.
- CURRENT_ROOT_AND_SAVED_CHECK_ACTUAL.json — перенос и saved CHECK0.
- FINAL_CURRENT_REVIEW.json — независимый source peer.
- FIRST_ALIAS_READY_REV1.json — frozen FIRST8030 до реализации.

Genuine fullcopy, canonical all48, полный набор ветки и public ещё pending
на момент этой записи. Saved CHECK не заменяет эти этапы. Ни результатов
новых public-пар, ни восьми выполненных целей этим отчётом не заявлено.
Фактические позднейшие genuine/full результаты добавляются отдельной
записью после процесса; исторические receipts не переписываются.

## Позднейшая проверка genuine: история COPY-repair

Первая actual genuine fullcopy session94077 завершилась exit1 за3.90с.
Это не PASS. Ошибка возникла в TMP metadata-copy до экономического пути:
в ROOT5206 уникальных aliases, а COPY породил5255 raw spellings, включая
49 повторов одной нормализованной identity с теми же ожидаемыми SHA.
Строгое отвержение дубликатов в producer сработало по контракту.

Исправлена только COPY-функция тестового helper: исходные alias-ключи
индексируются по нормализованной identity, эквивалентные /tmp и /private/tmp
находят исходный явный alias; повторный перенос обновляет единственный
существующий raw key. Уже исходные нормализованные дубликаты отвергаются,
несовпадающие ожидаемые/фактические SHA и escape не допускаются. Hashed
plan/MF/source/input и native bytes не переписаны. Producer b0 остаётся
строгим; тело genuine и финансовые assertions не ослаблены.

На минимальном AST-reproducer исходный helper дал3FAIL/1PASS; те же4
случая после исправления GREEN. Родительский CHECK старых12 + новых4
дал16PASS за3.74с, session87156. Независимый peer9571194b… подтвердил
область и свои16PASS. TEST2 patches установлены, installed CHECK0.
Это synthetic/SOURCE/metadata проверки, не успешное выполнение genuine.

Actual genuine_retry2 session20395 завершился exit0: один genuine testcase
за171.45с, без failure/error/skip. Подтверждение — parent receipt
a5f6c9f393d7a36a4aa03d6a0108c5da28137ea8190b65c788e997095d19edf0
и соответствующий JUnit. Исходный первый failure сохраняется отдельно.
Это выполненный genuine в TMP, не новое ROOT public-открытие.

Actual canonical all48 session19305 завершился exit0: 240PASS за242.16с,
12warnings, 0skip, уникальные240 testcase IDs; genuine включён. Девять
фактически установленных модулей, включая alias-index regression, вошли
без private SOURCE/test overlays. Parent receipt
3e270ca0af286c4de16993836b48c579b1746cc1d5186c479eeae03db04760d0.

Actual refresh session77004 завершился exit0. Все пять команд прошли:
svod2.534с; itog3 2.636с; C17 write0.029с; C17 check0.028с;
primary CHECK159.842с. Parent receipt
8b6d9d46f0533f701d33e66a45f8a1819b1079de7d6a4ceb4198a11413ae28c7.
Все3321 защищённых SOURCE/data файлов после команд побайтно прежние;
три предусмотренных derived-отчёта обновлены намеренно.

В genuine_repair/ сохранены восемь точных proof-копий: failed JUnit,
parent cause, copier source peer, retry receipt+JUnit, canonical receipt+JUnit,
refresh/CHECK receipt. Ни исходные failures, ни старые hashes не переписаны.
Реестр2673, попыток2754, открытий127, best122 по-прежнему7/8.
Полный набор ветки48 ещё pending: collection и metadata freeze следуют
только после нового коммита этой записи. Новых public-открытий, public GO
и достижения8/8 здесь нет. Ожидания public остаются подготовленным текстом,
а не canonical разрешением. После actual full48 будет отдельная запись.
