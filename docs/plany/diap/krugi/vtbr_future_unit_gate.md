# VTBR: будущий unit gate, НЕ открытие V

Статус: подготовка необходимой проверки известного input-дефекта.
Ни одной строки V/2022+ OHLCV или результата стратегии не читалось.
Новых сигналов/источников прибыли/коррекции raw здесь нет.
C106 author source-freeze сохранён. Исторический GO не дан.

## Подтверждённое корпоративное событие

VTBR, обыкновенные акции, ISIN RU000A0JP5V6:
5000 старых акций номиналом0.01руб →1 новая номиналом50руб.
Это консолидация, не денежная доходность/дивиденд/обычный split-up.
Номиналы — параметры выпуска, НЕ рыночные котировки.

[Эмитент: материалы ГОСА2024, решение8, стр.2–3](https://rabota.vtb.ru/media-files/vtb.ru/sitepages/agm2024/agm2024-add10-4d.pdf)
задают5000:1 и порядок определения даты конвертации.
[Эмитент: «Типы акций и листинг», блок11.07.2024](https://www.vtb.ru/ir/shares/listings/)
указывает11июля2024 как дату конвертации и неизменность доли
участия/общей номинальной стоимости пакета. Читался только этот
корпоративный фрагмент, не котировки страницы.

[MOEX71135, опубликовано11.07.2024 16:03:09](https://www.moex.com/n71135?nt=101)
возобновляет торги с15.07.2024 после завершения конвертации.
[MOEX71157, опубликовано12.07.2024 13:15:56](https://www.moex.com/n71157)
вводит новые параметры выпуска с15.07.2024: номинал50руб,
число бумаг5369933893. Торговый код/ISIN идентифицируют тот же актив.
У71135 указан TQBR лот1акция — торговая единица, не OHLCV.

Следовательно11.07 — issuer conversion date;15.07 — market
resume/new-parameter effective date. Не смешивать их в action.
Для баров будущий адаптер привязывает границу к объявленному
15.07.2024, а не угадывает её по скачку будущей цены/ликвидности.
Какую единицу поставщик уже применил — ЭТИ ИСТОЧНИКИ НЕ ДОКАЗЫВАЮТ.

Доступ: web open страниц дал internal error; полнотекстовые
первичные news-пакеты получены HTTP200 по
[MOEX ISS news71135](https://iss.moex.com/iss/sitenews/71135.json) и
[MOEX ISS news71157](https://iss.moex.com/iss/sitenews/71157.json).
Это endpoint новостей, не candles/securities/history. PDF эмитента
и его ограниченный listings-фрагмент также получены HTTP200.
Первое получение было с отключённой TLS-chain проверкой после
ошибки стандартного trust store. Это ограничение затем устранено:
повторная загрузка ВСЕХ четырёх документов — VERIFY ON, HTTP200,
hostname checking=True,CERT_REQUIRED. Системное хранилище не менялось.
Root лично полный текст не получал; это подтверждение исследователя,
не заявление о root personal confirmation.

Публичный CA подход взят из разрешённого R-only
`krugi/c87_indeks_polnyj.md:6–9`; private certificates не искались.
Публичные root/sub CA скачаны по HTTPS со стандартной проверкой:
[RootCA](https://gu-st.ru/content/lending/russian_trusted_root_ca_pem.crt),
[SubCA](https://gu-st.ru/content/lending/russian_trusted_sub_ca_pem.crt).
Затем в отдельный `ssl.create_default_context(cafile=certifi.where())`
добавлены эти public PEM через load_verify_locations(cadata=...);
это combined trust bundle только для этих запросов, без install/sudo.
Subject обоих: C=RU,O=The Ministry of Digital Development and
Communications,CN=Russian Trusted Root CA / Russian Trusted Sub CA.
Root notAfter27.02.2032 21:04:15GMT; sub06.03.2027 11:25:19GMT.
PEM SHA root:
`936a43fea6e8e525bcc0f81acd9c3d21b4fc4b9b68acea7906d698005afc6504`
PEM SHA sub:
`f0ae589f36774f29ef3648f7984b08d42fcce6f1ffeeb6236d773daeb2744ea6`

Проверенные TLS-on bytes обоих ISS JSON и issuer PDF ПОБИТНО
совпали с прежними SHA ниже. Listings HTML динамический:
TLS-on whole-page SHA изменился на
`e624fdd45dfbd03546c01a916051d507dbefcc4e62d0986d0156c3a2a28039ca`,
но normalized-whitespace corporate paragraph11.07.2024 точно
совпал с ранее прочитанным текстом (до первого «Сообщение...»).
SHA этого bounded paragraph:
`6bc3fe7614ec16b74aefb13b9310337fd48082654463db0d1dc55c2bd6668a86`.
Не утверждается побитное совпадение динамического HTML целиком.

Отпечатки полученных публичных документов (не рыночных данных):
MOEX71135 JSON:
`d1feea2d03365682763c8a2f20ab55d39a602dae088be3aa245c3b1225600a9c`
MOEX71157 JSON:
`6926e057ee6ab44999ce7c1662f27809140c37e98e14a28bcdf7c690f79b30aa`
Issuer AGM2024 PDF:
`961eaf2099ba5d1f12b4e515a6ff46ddeefcb26b46de76345d98405a141c338f`
Listings HTML (страница изменяемая, использован только блок2024):
`f26da034c795d542ec03d5eef132d66f0e9bb5ff4df14066205feba6dc5bcdb9`

## Что известно и что НЕ установлено о repo

Root передал описание старого долга: price «склеена», volume — нет,
DPS basis ещё не проверена. Это known-report definition, НЕ новый
самостоятельный data-audit. Старые razbor/V/PnL файлы не открывались.
Не утверждается ни направление склейки, ни текущий масштаб DPS,
ни то, что volume действительно измерен в акциях, а не лотах.
Само слово adjusted не задаёт old-share/new-share/total-return basis.

## Обязательный gate первого законно допущенного V-кандидата

Только после его полного R-допуска и отдельного root V-разрешения:

1. До чтения записать ограниченный input-unit audit scope; выбрать
   необходимые корпоративные даты и DPS records, не раскрывать
   соседние стратегии/OOS/итоговую прибыль. Сначала metadata поставщика:
   OHLC adjustment policy, volume shares/lots/turnover, DPS per-share
   unit, last-cum/ex-date/pay-date и revision policy.
2. Установить actual price basis отдельно для OHLC до/после границы,
   включая historical back-adjustment. Один близкий ratio не является
   доказательством: genuine price move может сосуществовать с factor.
   Все pre/post indicator windows/labels/marks должны быть в одной
   объявленной единице. Не выбирать basis по лучшему PnL.
3. Для КАЖДОГО потенциально начисляемого DPS явно установить:
   per old-share или per new-share, cash currency, numerator и
   reference-price basis на применяемой engine entitlement-дате.
   Коррекция цены не доказывает коррекцию DPS. Payment date сама
   по себе не определяет unit. Tax действует один раз прежним правилом.
4. Для volume установить shares или lots и исторический lot size.
   Проверить согласованность price×share-volume/денежного оборота.
   Склейка OHLC не означает склейку количества; factor для lots
   нельзя вывести одним5000 без metadata торговой единицы.
5. Независимый same-cash known-answer: одна и та же экономическая
   позиция через консолидацию/дивиденд в native share ledger и в
   derived constant-share basis. Проверить cash/dividend/marks/
   turnover/fees и основной log-net, не только исчезновение ценового
   разрыва. Консолидация сама не создаёт trade/fee/PnL.
6. Если единицы/metadata остаются неизвестными, unit gate FAIL:
   не допускать центр молча, не объявлять ошибочный input прибылью.
   Коррекция — отдельное предсчётное action/review/proof до V RUN,
   не silent fix после просмотра результата.

## Возможные derived actions, выбор только по установленному basis

Обозначим K=5000, q_new=q_old/K. В native units цена и per-share
DPS новой акции соответствуют K старым долям. Выбрать ОДНУ
каноническую единицу, версии price/DPS/volume описать раздельно:

- Old-share basis, если raw native: после события OHLC/K,
  DPS_new/K, shares_volume*K; до события без изменений.
- New-share basis, если raw native: до события OHLC*K,
  DPS_old*K, shares_volume/K; после события без изменений.
- Если цена УЖЕ в выбранном basis, price_action=identity.
  DPS/volume тогда исправляются только при ДОКАЗАННОМ несовпадении
  их собственных units; не применять второй раз price factor.
- Если price total-return-adjusted, отдельное начисление DPS может
  быть двойным учётом. Нужен raw-price view/отдельный derivation,
  а не механическое одновременное total-return price+cash dividend.

Это формулы единиц, не установленная трансформация repo.
Предпочтительно forward-приведение к уже зафиксированному R basis:
не использовать будущее событие для изменения старых R-сигналов.
New-share/back-adjusted ветка допустима только при доказанном
совпадении с принятой исходной единицей/инвариантности; иначе
отдельное решение о новом input-view/proof ДО V, не тихий пересчёт R.
Обязательные размерные равенства known-answer:
`q_old*P_old = q_new*P_new` для чистого corporate conversion;
`q_old*D_old = q_new*D_new`; `D/P_reference` инвариантен basis;
денежный turnover `P*shares_volume` также сохраняется.
Это символические checks, не финансовый расчёт по V.

Action schema до разрешённого чтения/применения:
ticker/ISIN/event type/K/conversion date/market-effective timestamp,
source URLs/SHA, input source version+declared basis per field,
expected metadata/schema, chosen canonical basis, field transforms,
already-adjusted marker, selected bounded input hashes, proof version.
Unknown source/basis/double-application =>FAIL, не heuristic fallback.
Original/reference и derived views не alias; raw immutable.
Прежние R/frozen proofs не переписывать и не менять цели/меру.
Future-price/volume mutations не должны менять historical actions,
past labels/positions; входные gate-решения отделить от стратегий.

Текущий итог: факт5000:1 и даты первично сопоставлены;
repo price/DPS/volume basis — НЕ ПРОВЕРЕНА. Никакого V GO.
