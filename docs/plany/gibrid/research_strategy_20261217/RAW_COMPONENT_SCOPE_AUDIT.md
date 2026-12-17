# Что ещё содержат собственные бары сверх daily RV

Code/fieldnames/existing-passport audit; новых source/schema scans, bar/RV/closed-output values, fits/metrics и HTTP не было. **RV-only DYN теряет часть доступной raw-path информации; это не делает representation improvement бесполезным.** Но простое добавление overnight/jump/semivariance под новым именем уже не новый механизм: найдены прямые старые испытания.

## Реальные доступные носители и границы квалификации

| Носитель | Существующий DEV graph | Что действительно подтверждено |
|---|---|---|
| Daily RV,J,BV | `bv558.matrix:14–28`; signed `g006/checks/a558/VERDIKT.md` | Fixed17 bounded2016/2018, точная archived реконструкция из последовательных close; J=max(RV−BV,0), C=RV−J. Не latent jump truth |
| timestamp,open,close | `parts522.read:21–27`; bar SHA в A522/A558 и `queue661.panel_data` | Stored bounded bar records входят в hash; close→close реконструкция подтверждена. **Open как реальная opening-auction/первая биржевая сделка независимо не доказан**; это stored first-bar open |
| high,low,volume | `krug111_113.indicators_until`/`krug141_143.indicators`, `g006/personal/OUTPUT_CONTRACT.md:21` | Код умеет читать шесть OHLCV полей, старый profile scope нормализует их. **A558 не удостоверяет high/low/volume**; independent historical construction/volume units остаются ограничением `S02_VOLUME700_CHECK.md`. Не наследовать автоматический all-field admission от whole-file SHA |
| rsv_neg/rsv_pos, morning/midday/evening RV | `state66.NUM`, source writer `intraday_features.py` | Producer formula и старый personal S01 normalization `(ticker,date,rv,jump,rsv_neg)` известны. A558 непосредственно сравнивает RV/J/BV, не доказывает все derived fields по одной своей подписи; границы их старого допуска надо сохранить |

Здесь raw S01/S02 — legacy названия своих ежедневных/барных корпусов; они не тождественны S01/S02 заголовкам общего внешнего `sources/README.md` (NCC/опционы). Новый источник/новая реконструкция по смешанному namespace не объявляется.

## Точная граница overnight и первого бара

`parts522.decompose:30–51` даёт C0=предыдущее stored close на более ранней личной дате; O1/C1=первый stored open/close новой даты. g=ln(O1/C0), a=ln(C1/O1), r=ln(C1/C0)=g+a; **boundary=r²=g²+a²+2ga**. Остальной intraday вклад — сумма последующих close→close squares. Это точное разложение archived target, не ночной clean return plus независимый intraday noise.

Первый stored бар не обязательно начало основной сессии, gap может включать несколько суток и missing early bars. Нельзя назвать g «истинным overnight auction gap» без дополнительного source proof. Нельзя убрать 2ga, заменить boundary наg²+a², переоценить target или использовать current-session first bar в 09-прогнозе. На момент общей поздней выдачи его допустимость — отдельное зарегистрированное clock условие.

BV включает соседние абсолютные close-return произведения **внутри одной даты**, по `bv558.rebuild:36–42`; первый boundary return может участвовать в паре с последующим return, но пара через два дня обнулена. J не аддитивный набор отдельных r² и не надёжная физическая разметка jump/continuous/overnight. Semivariances source writer суммируют r² по знаку global close-return, поэтому boundary тоже распределяется по знаку; компонент не чисто intraday. Time-of-day buckets назначаются timestamp нового бара, не временем появления всей накопленной boundary-новости.

## Кто уже использует информацию

| Объект | Фактическое использование | Что не следует утверждать |
|---|---|---|
| H152 direct online head | Три state bits: last-known J/RV≥.5, turnoverZ_N22≥ln2, D>0; w_i и state calibration | Не continuous fitted response к каждому компоненту. Downside/AM/PM из `state66` не попадают в H152 только от импорта `design` |
| Closed K14 | Current RV1/5/22 и currentJ + lagJ5/6/8/10/12, индивидуальный OLS | Не отдельная overnight/semivariance модель; current-input clock не 09 |
| H152 inherited M/D | Market/RVI/calendar/capped fixed blends; turnover uses close×volume. D — announced dividend addition | M не надо отождествлять со всеми unused functions импортированных 111–122. Наличие вычисления bar r в turnover helper не доказывает, что выбранная доля 141 использует его знак |
| LG | `t3.core.prepare:67–77` берёт 234 feature names; `common/data.OWN_FEATURES` содержит RV,RSV±,BV,J,AM/PM,skew/kurt,volume,close,HAR lags | Эти field names доступны общей модели, но все actual nested selected-column sets/importance не декодировались. Не выдавать наличие признака за эффективный свободный личный coefficient/доказанную полезность |
| Old own XP/новый DYN A | `revisions596.trajectory`/`repeat601` и A_DESIGN наблюдают только ежедневную RV с качеством/keys; DYN A — joint log-RV likelihood | У DYN нет signed returns/firstopen/semivariance только потому, что underlying file их имеет. Они могут добавлять информацию **относительно входного dailyRV path**, даже будучи функцией полного raw-bar path |

## Ближайшие прямые предшественники — не называть это новой семьёй

- **522/К 525**: отделение первого close-transition от остальных, память/перенос между двумя частями. **523/К 526**: точные g/a, sign(ga), преобладаниеg²/a², матрица E[ww′] и cross term. Сложение согласованных quadratic moments при одинаковой мере алгебраически равно оцениванию общегоr²; удаление off-diagonal не новый источник.
- **583/К 586 ORIGIN**: continuous component, исключение first transition, частота изменения цены; уже сама гипотеза различной персистентности частей.
- **661/К 664 OPEN**: remaining coordinate b=g−a при fixedr, compensated opening energy, revisit/directional contrasts, строгие controls дляg²/a²/общей амплитуды. **660/К 663 и 561/К 564**: порядок первых close transitions; ни sign compensation, ни first-open residual сами по себе не новизна.
- **66–68/state66**: AM/PM/concentration/downside/J-share/interactions; **562/К 565**: concentrationBV и asymmetry parts с private transfer. **587/К 590**: clock semivariance. **649/К 652**: negative-response/sign arrival clock. Parkinson/GK/body-range alternative measures есть в 111–113/120–122. Source law/estimator/clock у этих объектов различаются; одно отсутствие допуска не доказывает неинформативность всех компонентов.

## Практическое решение без очередного псевдонового круга

**Самостоятельного нового не повторяющегося model test по одной лишь замене RV на overnight/intraday/J/RSV из этого аудита не установлено.** Не предлагать ещё один generic ratio/clip/window/private slope и не запускать круг. Точный direct precursor OPEN661 существенно ближе, чем общая ссылка на HAR-J; старые отказы не стираются.

Не исчерпаны все 51 индивидуальные задачи и все возможные процессы по vector measurements. Возможное продолжение после текущего DYN — **явно новый совместный observation/transition law двух наблюдаемых marks**, проверяющий, меняет ли компонентный состав при fixed dailyRV условную дальнейшую динамику, с matched RV-only process и одинаковой сложностью/оценочной мерой. Но это пока не карточка: сначала надо предъявить конкретную идентифицируемую joint law и математически отличить её от 523/583/PARTS563/OPEN661 и старых measurement/process семей. Сейчас этого доказательства нет. Оно должно опираться на extra mark, например b или signed energy, а не переименовать один и тот же RV в два латентных слагаемых.

Это сохраняет полезную информацию для DYN: raw path потенциально богаче dailyRV; высокий шанс улучшить representation не равен установленному доступному gain, а source-field availability не равна new-family novelty. Приоритет — закончить уже зарегистрированный индивидуализированный process/baseline clock audit; component-family расширение не создаёт ещё одного немедленного fit или обещания цели.
