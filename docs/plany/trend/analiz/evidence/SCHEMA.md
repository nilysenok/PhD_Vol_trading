# Т-010 definitions, no strategy changes

TAPE.parquet: two authentic fixed fullprefix replay accounts, all17, actual
own H1/H4 index/day and source start labels. `s=desired_native*cm`, `p=shift1(s)`,
`pp=shift2(s)*(1-xc_prev)`. Nativeclose event is previous own source bar for
p-delta accounting. PhysicalUTCclose is UNKNOWN. Index labels notfillstamps.

MODEL_TRADE_EPISODES.csv: unweighted original account `p>0` flat-to-flat,
closing-fee bar attached; fullprefix origin preserved, PnL clipped toMAIN.
Completed primary requires source entry/exit withinMAIN AND observed exitfee.
MODEL_FILLS.csv: all fullprefix p-delta accountingevents; `fee_pp` perbase
accountcapital, delta is not shares/rubles. `entry_weight` etc arebaseweights.
S4_131_MAIN_FILLS.csv: exactsame originalschedule withouter_weight and explicit
portfolio_fee_pp/portfolio_capital_weight_delta; no cross-account netting.
S4_131 ranked/TOP CSV: all *_pp monetary fields ALREADY outerweighted2/3D,
1/3A. Base entry/mean/max weight kept; portfolio_*weight explicit separately.
Price-only percentages, durations, sourceevents are never multiplied byalpha.

TOPceil5%: completedonly count211, rank NET AFTERouterweight. Winning-sum
share denominator is sum of positiveNET ofthose samecompleted, nottotalnet.
218boundary-inclusivefragments andtheir ranking areseparate cohort.

Held-session duration counts distinctownsession day withp>0. Event-calendar
days and nativebarcounts separate. Mixed H1/H4 bar counts not comparable;
no claimed physical hours. Eventclose decisions atlastobservedday maylack
next monetarybar; TAIL records known targetdelta withoutinventingfee/E/price.

Gap: overnight ifday_i!=day_previous (weekends/longclosures included), else
same-sessionnativegap. ForH4, internal H1 gaps alsogiven within-session;
H4firstO/lastC/count/labels exact. Dividend usesoldnativeTF denominator.

Entrypriceeffect1ownbar, exitpostpriceeffect1ownbar, close-path MFE/MAE are
posthocPRICE-only diagnostics, no high/low or optimizedexit/entrymodel.
NEXT−CLOSE is samefixedschedule/sameC: (pp-p)*ln(O/Cprev) +
pp*ln1p(div/O)-p*ln1p(div/C), partitionentry/exit/resizeup/down/unchanged.
Durationbins<=5/6..20/>20 onfullycompletedownactivesessions, weightedjoint.

Old S3h wNu fixedsize givesnearly0 withintrade sizeeffect. Constant-entry
sizecounterfactual holds ONLY eachtrade's ownentrysize onexistingheldbars;
grossdelta andfeedelta addtonetdelta; notanewtradablescheduleorcapitalclaim.
No cash RF allocation totrades. Allfinancialflows fixednominalsum G-C,
notbrokerexecutionrecords/geometrictradewealthreturns.
