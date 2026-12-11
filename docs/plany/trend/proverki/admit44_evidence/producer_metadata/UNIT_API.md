# UNIT44.1 API после независимого RED, до GREEN

Официальная amendment commit294b106fb. Original11/patch3a14 и before-fix
статических багов сохранены в preunit44_294b106fb/, не перезаписываются.
Scientific actual44=0; ROOT43 frozen/full53691. Только TMP реализация,
НО начало изменения научного source после независимого RED oldbehavior.

Scope: новый cel_unit44.py (7new+5wiring) + узкиеNEW44 hooks в sel44,
run44,cmd44,doc44 и TMPsel25. Grid24names/floor/targets неизменны.
Oldshadow/C02/control и globalM.bar_series не редактируются.

## Pure unit interfaces

- UnitPricingError(ValueError) — только денежная несопоставимость;
- pair_ok(ticker,left_dates,right_dates,decision_day,include_current=False)
  → bool scalar/array, boundaries только IRAO2015-01-20, время знаний
  monthly strictbefore f/barclose включает свой уже полученный quote;
- level_mask44(mk,pt,f) → bool17, только LEVEL HH/rank/abs;
- wp_mask44(mk,pt,f,old_series) → bool17, только USED WPA scalar;
- review_quality44(mk,pt,f,old_wp_series) → dict level/scalar/ok,
  каждый bool17, ok=level&scalar;
- phase_units44(base,bar_days,ticker) → UNIT allow-mask bool[n],
  True при original b0. Публичный phase_result обязан q=b&mask,
  то есть не создавать позиции вне original b. Latch до original b0;
- cash_issues44(bars,s,ticker) → list[dict] с обязательными ticker,
  leg(close/next_gap/next_intrabar),bar_index,day,left_day,right_day,
  exposure,reason;
- assert_cash44(bars,s,ticker) → None либо UnitPricingError ДОG.

LEVEL-invalid исключается ДО percentile mean_places. WPA-invalid USED
scalar только ANDok, не меняет ranks корректных LEVEL. Economic false/
min20 undefined не являются ни одной unit mask.
Monthly level masks HH126/abs63/rankL одноэпоховые; tail/WPA unitless
только pairwise используемые scalar endpoints. WPA без нового полного
warmup: старое усечённое504/min20/firstbar-long+finite. Economic false/
min20 undefined отдельно, не новыеunitinvalid pct masks. Mixed корректные
pre/post outcomes разрешены. Никогда не менять старые long/up/scalar values.

## Existing public behavior hooks для RED

scores44(mk,pt,f) на старомsource допускает mixedlevel IRAO и влияет на
S20 pct остальных. Новый scores44 дляВСЕХ q44 kinds сначала maskHH/mom,
потом mean_places; review25 ANDquality отдельно при прежних economicflags.
phase_result существующий: commonphase-unit mask всем44, до Bpeak/F math;
для C invalid used-return window → rejectphase, неloss0 и неtrim.
positions25 существующий: поactualresult s послеalloc/mul вызватьassertcash
толькоприq44_kind. Ни новыйтипP44 сам,ниq44='' probe не включаетguard.
RED должен показывать неверное numericalbehavior старых методов, не
ImportError отсутствующего U-модуля. Новые purehelpers тестируются послеfix.

giveback_phase(base,mult,close,arm_pct,retain_pct,unit_ok=None) сохраняет
original knownanswers приunit_ok=None; production44 передаёт causal mask.
tail_concentration(close,w,return_valid=None): безmask original formula,
сmask return_valid bool[n−1] invalidpair не вычисляется/NaN, полноеW требуется; production отдаёт
правильную ownpair validity, а oldC02shadow не пересчитывается.

## Ledger/cash/UNKNOWN

AttemptLedger44(path,run_id,source_manifest,input_manifest,*,resume_of=None)
вrun44; run_krug44(...,log=print,*,ledger=None) получает
реальный frozen context. Productioncmd создаёт frozen bounded source/input
manifests до full17; isolatedrunner передаёт свои actualpinned manifests.
source_manifest/input_manifest — реальные JSON object файлы; SHA256
actualbytes закреплён в receipt и проверяется перед каждым событием.
development_ledger44 захватывает bounded postload raw+dv Market state:
все Bars attrs (включая cal/fown/fmkt и None), cal/ref/rate/ev/mode/last,
accepted svod и отдельный reporting rate. Mutable caches исключены.
Typed digest хранит dtype/shape/content SHA, None и точные float bits;
unsupported type — отказ, без repr/address/NaN→0. Identity и clock
validation разделены: optional svod/ev announce=pd.NaT хранится явно
как pandas_NaT либо datetime-array bytes, не 0/None. Required clocks
Bars.day/days, Market.cal/last/rate.index, report rate.index, ref.idx/own
date endpoints отдельно проверены: NaT/future обязательного времени — отказ.
ledger.assert_inputs(bundle,rate) повторяет этот digest до reference,
до каждого нового descriptor и после полной модели до completed.
Изменённый postload state — явный отказ, не новый manifest задним числом.
started(name),completed(name),blocked_unit(name,reason) принимают точное
каноническое имя-string из grid24. Mode razrabotka_full17_close_next.
Receipt содержит run_id/resume_of, UTC ISO8601Z, paths и actual SHA.
Повтор run_id запрещён, продолжение требует explicit resume_of прежнего
run_id. События append-only/fsync/flock, 8 mandatory fields по L77.
started ДОdescriptor wides, completed ПОСЛЕ всей точки; UnitPricingError
→ blocked_unit+re-raise, runstop ДОappend. UTC/8mandatoryfields строгоL77.
attempted_names44(path,registry_names=()) / attempt_count44(...) =
distinct union started full17 names и canonical registry44 names, не events.
Context отсутствует ⇒ отказ full17 run до новых моделей, неsilentnoledger.

Cash exposure точь-в-точь engine: s_eff=s*cm,p[1:]=s_eff[:-1],
pp[2:]=s_eff[:-2],pp[1:] *=1-xc[:-1]. Rawrc/ro endpoints отдельно для
close/gap/intrabar. Ненулевой несовместимый leg⇒UnitPricingError доM.

Removed hypothetical: сначала structural lag positions/counts иcashissues.
При любойinvalidcarry весь финансовый attribution stream этой бумаги
UNKNOWN сreason; M.bar_series длянего НЕ вызывать. Это консервативный
диагностическийscope, остальные известные streams учитываются отдельно.
DOC показывает known/unknown day scope иknown-positive share отдельно,
не превращаетNone в0/общуюдолю. Actualcashfailure всегдаблокируетмодель.

Independent oldbehavior RED:4 failed,1.76s, log /tmp/test44/red_old_public.log
SHA58d9b588cebd59975710a4bd590ef86b47bf8c09ac806d2a6bacaa9b97a56f97.
Source TMP после RED реализован; GREEN/new synthetic/actual44 не запускались
автором. Для исполнения требуется отдельный parent GO.
