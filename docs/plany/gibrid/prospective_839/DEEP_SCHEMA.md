# 839: таблицы фиксированного разбора

Разбор следует DEEP_PLAN, frozen519beb9cb. Этот schema/code подготовлен
во время обучения до current quality. Никаких новых candidates, refit,
амплитуд, masks или episode-deletion метрик. Primary math helpers —
analysis839.py, driver — report839.py, renderer — narrative839.py.

Pure: `python3 -W error -m models_v2.gl3v.gibrid.report839 --self-test`.
Scorer pure: `python3 -W error -m docs.plany.gibrid.prospective_839.scorer_synthetic`.
Реальный report до independent quality PASS не запускается.

Все таблицы имеют branch/block/h, если иное не указано. Counts ниже
описаны для зарегистрированных54 ключей/6 внешних срезов, не результаты.

| Файл | Строки | Дополнительные поля |
|---|---:|---|
| summary | 6 | S,L_J,C,I,K,V837,F835 |
| direction_cost | 90 | pair,linear_gain,convex_cost,ordinary_delta,positive_names; I/C и S/14controls |
| name_gain | 1530 | pair,ticker,gain,assessed_rows,positive; original M17 control-minus-candidate contribution |
| profile_days | зависит от s/v групп | pair,grouping,group,W,n,ordinary,profile,scale |
| profile_totals | 180 | pair,grouping,ordinary,profile,scale |
| component_gain | 18 | rule I/S/K, shared/kge/intercept/calendar/source/cap_linear_gain и whole linear_gain/convex_cost/ordinary_delta |
| borrowed_gain | 648 | rule,state,issued_rows,assessed_rows,gain; исходные M17 weights |
| query_identity | все4530 origins | date,ready_active,full_active,raw_logratio_sum,capped_logratio_sum,any_pair_cap,max_raw_identity_error |
| delta_norms | 918 | ticker,active,delta_norm,rank_pass,fitted_S,rows,q_states,vintages,query_private_ready |
| rank_spectra | все сохранённые singular values | kind,index,sigma,reference,tolerance |
| source_coverage | 54 | m,D,rank,rank_required,rank_pass,donor_vintages,query_vintages,common_only,fallback |
| source_state | зависит от weekly states | control,vintage,issued_origins,assessed_rows,gain |
| concentration | 84 | control,gain,positive_days,days,top_day_gain,without_best_day,without_best_five |
| daily_extremes | 840 | control,tail,rank,date,gain,source_vintage,target_mode,target_mode_names,target_unique_dates,target_known_names |
| target_extremes | 14280 | control,tail,rank,origin,ticker,target,target_known; все17, включая NaT |

Target_extremes добавляет exact vector к summary модальной даты.
Cross-h совпадение проверять по ticker+target, а не только target_mode.
Это target identity выбранных фиксированных best/worst5, не новый score
после удаления эпизода и не выбор event window.

Profile вес каждой ячейки — прежний1/(17*n_i) до группировки s/v,
внутри группы не перенормируется. Component gains линейны, общий
convex cost не распределяется по компонентам. Сумма delta0 даёт лишь
geometric mean ratio1, не отсутствие QLIKE scale: synthetic cosh>1
проверяет этот контрпример. S/I — refit, S/K — один fit/privatequery q0.
