# Forward closed adapter: metadata/code audit

17.12.2026. METADATA AUDIT COMPLETE; no actual final admission. PLAN.md is the read whitelist.

## Exact data whitelist before footer/projection

HAR-J root: ../PhD_Vol_trading_gl3v_harj/docs/plany/harj/ITOG2/ryady.
Only HARJ_K14.L6250.J5-6-8-10-12.W62.U125{,_T2019}_h{1,5,22}.parquet.
K11 is a separate historical anchor, not inspected here.

LG root: ../PhD_Vol_trading_gl3v_lgbm/data/regen/gl3v_lgbm/nh/ryady.
Only LGBM_NH_{full,T2019}_h{1,5,22,22k1}.parquet.
Non-k1 and k1 remain separate; h5A/h1P excluded.

XGB root: ../PhD_Vol_trading_gl3v_xgb/data/regen/gl3v/XGBTIK.
Only ryady_x026/XGB_X026{,_T2019}_h{1,5,22}.parquet and
ryady_x032/XGB_BAZA{,_T2019}_h{1,5,22}.parquet.
OPORA_LOGHAR is a distinct anchor, not XGB_BAZA, excluded here.

Scopes are full2017-2025 or T2019. Schema/footer/hash do not establish
causal fit/HP clocks or grant forecast read permission.

## Фактически разрешённые metadata операции

`metadata_v2.json`: 26 из 26 файлов существуют, schema/footer/opaque SHA и
projection только ticker/date/tp/step/rol/versiya. f, rv, opora, repl,
потери, p-values, seeds и численные footer stats не читались. Проектные
читатели не импортировались. Первое выполнение только обнаружило неверный
корень (0 файлов); оно сохранено как metadata_path_attempt.json, затем
исправлен путь. metadata.json — первый корректный manifest без versiya;
metadata_v2.json дополняет его version/target-key metadata.

В full каждый основной файл имеет 39 492 origin-строки; LG h22/k1 —
39 488. Даты origin 03.01.2017–30.12.2025, universe 17 совпадает,
дублей ticker/origin нет. T2019 projection имеет 4 284 строки у каждого
компонента, origin 03.01–30.12.2019, rol=test2019 и step=2019.
HAR-J и LG h1/h5 files дополнительно содержат val2018; она не проецировалась.

Дата target сохранена только как metadata. Full h1/h5/h22 заканчиваются
05.01/12.01/29.01.2026: это цели origin2025, не OOS2026 origins.
T2019 h1/h5/h22 заканчиваются 03.01/10.01/04.02.2020.
Origin и target-key SHA совпадают HAR-J/XGB/LG для h1/h5 и всех T2019.
LG full h22 имеет четыре отсутствующих origin-ключа, без лишних:
AFLT 22.07.2025, MOEX 04.03.2025, RTKM 20.03.2025, VTBR 04.03.2025.
Причина из metadata не следует. Нельзя молча inner-join или объявить
их исторически недоступными; source/version policy должна определить
их DOMAIN_INELIGIBLE до read либо считать EXPECTED_DELIVERY_FAILURE.

XGB x032 и x026 — шесть побайтно одинаковых файлов (opaque SHA).
Переименование не создаёт новую модель, новую историю или новый clock.

## Producer / forecast-column / units contract

Дополнительный source-only whitelist — транзитивные producers:
HAR-J harj_centr/ct_spec.py и harj_pod/pd_dvizhok.py;
LG lgbm_nhry/{spec,build,zapiska}.py, lgbm_nh1/steps.py,
lgbm_nh22/fit.py, lgbm_nht5/t19.py, t3/{core,eng,c2core}.py,
lgbm_irao/probe.py; XGB xgbtik/{cell,st4_cell,st38_ryad}.py.
Это текст кода, не его выполнение и не estimator/cell JSON.

HAR-J K14: ct_dvizhok.forecast/run_test → ITOG2/ryady export.
LG: lgbm_nhry.build.make → canonical LGBM_NH files. Важно:
исходный h22 field F — итог модели, исходный f — HAR-J опора;
пакет правильно переименовывает F в canonical f. h22k1 использует
сигнальный field отдельно. Canonical h5 f — геометрическое среднее
трёх seed-прогнозов, тогда как старый официальный loss — среднее seed
losses. Новый head имеет право оценивать свой single forecast, но не
подменять им историческую меру сравнения компонента без явного протокола.

LG version IDs из разрешённой metadata:
full h1 H1-N.OBA.P; h5 H5-NHS.DS; h22 H22-NHS.DS;
k1 добавляет .K1. T2019 h1 H1-N.OBA.PO.T19;
h5 H5-T2.N+O.t19; h22 H22-NH.P.t19; k1 снова отдельная .K1.
Default puti.lgbm(h22) выбирает k1; безопасный source adapter должен
задавать non-k1 явно, а не наследовать default.

XGB st38_ryady → st38_ryad.make_series, выбор версии из VYBOR_K11;
canonical f — apply_form версии, opora — отдельный apply_form опоры.
По exact metadata projection VYBOR_K11 база h1 T28lxc62gv100,
h5/h22 T28lxc62gv25, опора T28lxc62g_0; T2v для h1,
T2a для h5/h22. Их нельзя спутать в payload adapter.

Все f — положительный прогноз RV конкретной сессии tp, не средняя
будущего окна и не стандартное отклонение. h задаётся filename/producer,
а не step. Никакого умножения на 252, sqrt или percent-conversion.
Schema сама не хранит размерность исходных доходностей; exact raw-unit
ID должен быть связан с подписанным общим S01 target contract.
Совпадение metadata tp не доказывает численное совпадение RV.

## Причинные clocks: два разных доказательства

**HAR-J full.** ct_spec.pereocenka=12. pd_dvizhok.anchors даёт JanY;
bounds/train_mask: origin обучения < D−1 год, окно 62 месяца до этой
границы. pit_check независимо требует max target < D. Transform/filter
и OLS оцениваются на тех же прошлых парах. Выбор K14 как формы/окна/лагов
происходил исследовательски позднее: годовой fit PIT не превращает
post-selection версию в ex-ante выбранную в 2017.

**HAR-J T2019.** Отдельный run_test: origin2014–2017, target<=31.12.2017,
одна оценка применяется к val2018/test2019. K14 model-family selection
остаётся исторической research оговоркой ARCHIVE_G004; не переносить
full-fit Jan2019 в этот branch.

**LG full.** h1 steps.tr_step доказывает первую fit target<=Dec(Y−2),
ES target<=Dec(Y−1), при refit только target<=Dec(Y−1). Это не равно
доказательству HP clock: t3.eng._params берёт dissertation JSON,
spec.hp и hp_by_year. h5 full GF175 имеет двухлетний schedule;
step — только origin-year, не fit-year. h22 fit_step использует прежнее
P-деление и P.params JSON, F3/MON без ES. Общие fitted layers имеют свою
mature-error историю. Эти source строки устанавливают алгоритм, но
manifest не хранит по каждой origin HP-selection timestamp. В частности,
никакой HP2022 не признаётся известной на 2019 из year-label или наличия
файла. Exact effective-HP clock и source-layer clock требуют отдельного
подписанного producer metadata proof; здесь UNKNOWN, не PASS.

**LG T2019.** ARCHIVE_G004 и producers h1h22/t19/runners:
h1 PO fit<=2017, ES2018; h5 N+O base fit<=2017, layers frozen Dec2018;
h22 non-k1 P F3/MON fit<=2017, layers calibrated/frozen2018.
h5A refit2018 исключён. k1 имеет отдельный future-information blocker
ARCHIVE_G004 и не входит в предлагаемый causal input. h5 N+O family
выбрана после просмотра 2019 результатов: frozen numeric procedure
не устраняет selection bias. Эта оговорка обязательна отдельно от
причинности численного fitted state. Нельзя копировать full HP2022.

**XGB full и T2019.** windows.split(Y): tune_train target<Jan(Y−1),
tune_val origin year Y−1 и target<JanY, final_train target<JanY,
test origin year Y. Общий windows split следует проверять на точном producer path:
для выбранной семьи st35_stages → T12_28lxc62gvt →
T28lxc62gvt_5 → ST29 gmulti/gtune; st29_group.final_group
выбирает point/n через st6_pick.pick_multi по curves anchors2017..Y.
st35_derive.common_parts строит разные mv/mf на tune/final masks.
При Y2019 selection видит val2018; mv не является closed mf.
Это повторно использованное независимое доказательство
source_alternative_anchor_review/VERDICT.md §2, дополненное exact
metadata h/stupen/forma из VYBOR_K11; period2 и future2026 ветка
не отождествляются с audited exports. s2-val использует модель без
val-year; st6_ostatki объединяет anchors<=Y. Но exact выбранная ступень,
форма и отдельные source/state HP могут быть позднеисследовательскими:
annual split не доказывает ранний selection timestamp этих решений.
Особенно T2019 export — year_slice общего full run, НЕ отдельный
HAR-J-style fit<=2017: final trees могут использовать mature2018.
Это допустимость другого численного schedule, а не доказанный другой
эксперимент. Branch нельзя объявлять эквивалентным HAR-J/LG T2019.

## Положительный adapter/domain и оставшиеся блокеры

Механически определён adapter: immutable file SHA/version + branch + h,
projection forecast f только после будущего допуска, unique (ticker,origin),
проверка tp против независимого raw target-date oracle соответствующего h.
Для T2019 обязательны отдельные filenames и rol=test2019; запрет подмены
full slice, кроме явно задокументированного XGB canonical year_slice.
Домен существующих файлов — full origins2017–2025 / T2019 origins2019,
17 фиксированных имён. Val2018, origins2026 и loss/seed файлы не входят.
Никакого closed refit, пересчёта HP или восстановления раннего H152 не требуется.

Уже есть полный механический stream HAR-J+XGB на всех metadata keys;
LG h1/h5 также полны, h22 требует явно разрешённой missing-domain policy.
Это положительный forward path по адресации и metadata, не утверждение, что данный состав уже
удовлетворяет исходному составу гибрида или прошёл шесть ранних gates.

Блокеры до actual payload admission:
1. Qualified F 6/6, отдельная production card, composition compatibility
   и availability certificate для выбранных P/lambda/delta ещё не PASS.
2. Full effective HP/source-layer clocks и research-selection оговорки
   должны быть подписаны независимо для выбранного состава. T2019
   отдельный clock, не перенос HP2022 и не ранняя native training история.
3. LG h22 missing-domain и k1 запрет требуют явного contract. Пропуски
   не разрешают зависимый от Y subset и не уменьшение M17 denominator.
4. Exact raw units/target ID + численная positivity/delivery/correct-h
   должны проверяться уже допущенным adapter; здесь payload не читался.
5. Common closed stream/mask для всех controls, F-path не зависит от
   closed forecasts/errors/domain; отдельно immutable teacher discipline.
6. Ни metadata-coverage, ни PIT fit не доказывают итоговые quality/DM
   gates. Final/test2019 outcomes и любые OOS2026 этим аудитом не открыты.

CHECK: `python3 docs/plany/gibrid/source_closed_forward/metadata.py --check`.
Это повтор только metadata/schema/opaque SHA; проектные --check читатели
не запускались. Никакой новый forecast, loss, refit или final admission.

## Повторно использованное независимое HP-доказательство

source_alternative_anchor_review/VERDICT.md §3 уже доказал конкретную
цепочку LG VAL18_CHLENY: h5v.load → lgbm_t19.h5.spec_of →
t3s2.spec_of(f3.STATE=common) → hy2022; us.lgbc →
t3c5.fit.hp_ext использует median HP2018–2021. Это положительно
установленный late-HP blocker именно того архива, а не утверждение,
что любой LG final export имеет тот же clock. Здесь он не переоткрывался
и не переносился автоматически на canonical full/T2019 файлы.
Canonical h5 N+O member lineage до такого архива требует source-only
доказательства перед admission. SOURCE review не может удостоверять
before-origin input только по fit target cutoff или n_trees.

Дополнение whitelist до metadata projection: XGB
`docs/plany/xgb/tik/krug_11/VYBOR_K11.csv`, только h/stupen/forma.
Никакие M17/gain/p-value поля этого selection sidecar не проецируются.

Полная воспроизводимая проверка:
`python3 docs/plany/gibrid/source_closed_forward/check.py`.
Включает metadata replay 26 файлов, source-ID projection XGB и проверку
того, что actual read/refit/qualification flags остаются false.
