# Run1: serialization representation, не финансовая ошибка

FIRSTFAILSTOP run1 до own fullsim/У6. Max abs error1.000000082740371e-08,
threshold1e-8 не менялся. Saved-only investigation без raw/model/У6 чтения.

Два максимума registry.ret_k:
- 2558 gbr2q50+dv: raw ret25217.667058823529413, factor1.000233426704015;
  прежняя expected17.67118279, CSV17.67118278, sidecar17.671182779999999.
  r10(ret252)=17.66705882; r10(r10(ret252)*factor)=17.67118278 exactly.
- 2560 gbr4q50+dv: raw ret25219.243529411764705, factor1.000233426704015;
  прежняя expected19.24802137, CSV19.24802136, sidecar19.248021359999999.
  r10(ret252)=19.24352941; r10(r10(ret252)*factor)=19.24802136 exactly.

Author source contract: cel_run9.add_kal9 сначала сериализует R6 rows
float_format='%.10g' и читает round_trip, затем KAL.kal_values вычисляет
ret_k. append44 печатает registry%.10g, sidecar%.17g. Собственный ожидаемый
legacy projection пропустил промежуточный r10. Raw ret252 и финансовый
расчёт не меняются; это явная проекция на прежний serialization contract.

После root разрешения isolated scalar/AST RED:2known projectionfail,
2negative wrongstoredvaluepass0.02s. Тот же test после ONE-LINE fix:
4passed0.01s. Source изменения: только nested10g внутри поля
calendar_income_legacy в own44_metrics.py; ret252/rawcash/owncore/saved44/
EPS1e-8 не менялись. Before snapshot иPINS сохранены representation_beforefix.

Неправильные stored values17.67118280 и19.24802138 по-прежнему отвергаются
тем же threshold1e-8; global tolerance не расширялся. Все подробные values
и rawCSV в precision_result.json. Логи RED/GREEN отдельные, не перезаписаны.
Нужны peer exactdiff и parent scalarrepeat, затем отдельный numericalretry GO.
