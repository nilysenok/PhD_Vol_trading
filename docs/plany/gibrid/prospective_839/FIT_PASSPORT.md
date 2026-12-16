# К842: historical fit caller 839, проект до отдельного root grant

Код: models_v2/gl3v/gibrid/fit839.py и fitcore839.py.
Формулы/core/ordinary/codec остаются frozen ec24f1a1e;
signed metadata и independent proof frozen1c42753f9.
Реальные839 responses/fit до отдельного caller freeze не читались.

Чистая проверка:
`python3 -W error -m models_v2.gl3v.gibrid.fit839 --self-test`.
Проверены m8cold/no response/no fit, m9/m17 I+S, valid rank failure
с единственным fit I, fittedS=false/пустой betaS/certificate I_ONLY,
literal C unchanged, S/K один fit и private-only q0, exact Decimal
codec certificate и отсутствие object arrays в экспорте.

После root freeze и явного grant:
`python3 -W error -m models_v2.gl3v.gibrid.fit839 --support`;
проверка `python3 -W error -m models_v2.gl3v.gibrid.fit839 --support --check`.
Scorer/current targets/quality не входят в caller.

Preflight до первого np.load требует frozen source/card/core/caller,
signed input_validation54/918/rank_spectra/source/h, отсутствие ответов
на metadata этапе, global_potential_passed=true и все6 gates, exact54
allowlists и wholeSHA всех input839/native835/C838. Сам технический
metadata CHECK PASS без global6/6 недостаточен для обучения.

Только после guard: selected active native r=Y_h/L_J_h и двойной
source numerator Y_over_B*B, правильный target_anchor и joint v22<cut.
NPZ декомпрессирует весь запрошенный массив до [take]; только selected
ответы попадают в objective/export. Cold вообще не извлекает native r.

C копируется из immutable V838, original head index2. Запрашивается
только массив forecasts, не старые coefficients/responses. Остальные
головы I/S fitted отдельно; K использует fitted S с private q0. При
rank failure S=K=I, без S fit/certificate. Exact beta хранится только
canonical Decimal strings; сертификат проверяется после decode.
Выдача использует явную float64 projection, не заявляем её сертификат.

При принятой metadata структуре ожидается96 новых I/S решений,
108 certificate rows с cold placeholders и308040 значений C/I/S/K.
Actual support: >=9 ACTIVE/private-ready имён, >=22 известных query,
раздельно >=22 capped S/I и S/K differences; затем прежние3/4,9/12,
outer и6/6. Failure сохраняется как STOP_BEFORE_QUALITY, не subset.

Static blocker, найденный reviewer до истории: native835 не имеет
отдельного h scalar. Ошибочный archive['h'] удалён; используются exact
dev filename, signed839 h и native835 target_anchor=L_J_h{h}. Этот
дефект не дошёл до реального reader/fit. Формулы не менялись.
