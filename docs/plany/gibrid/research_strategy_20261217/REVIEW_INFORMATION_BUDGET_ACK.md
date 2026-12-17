# Независимый math-only ACK

Проверены §§2–5 `THEORY_INFORMATION_BUDGET.md`; conditional-mean QLIKE,
вложенный Bayes information gain и excess-risk тождества корректны при
заявленных интегрируемости, измеримости и одной фиксированной мере.
Две исторические эпохи не идентифицируют отдельные causal доли regime,
estimation, measurement и непредвиденной новости.

Для фиксированной группы W=Σw>0, A=Σwρ>0 unconstrained constant log-action
имеет b*=ln(A/W), gain=A−W−Wln(A/W)≥0. Это hindsight ёмкость класса действий,
не достижимая новая информация. При oracle поверх issued b использовать
остаточный ratio ρexp(−b); residual gain складывается с уже issued gain.
Пустая/нулевая масса — unavailable, исходные positive-target masks сохраняются.

Origin-common и name-only — пересекающиеся ненестированные разбиения.
Их gains НЕ складываются; даже при постоянном ρ оба могут отдельно снять
весь reserve. Детальный cell oracle — лишь невозможный perfect-outcome ceiling.
Для фиксированного ray G'(0)≤0 исключает улучшение t≥0 на той же мере;
это не запрет другого направления, эпохи или информационного семейства.
Календарные/name группы ex post не доказывают conditional predictability.

`python3 -W error -m docs.plany.gibrid.research_strategy_20261217.REVIEW_INFORMATION_BUDGET_TOY --check`
прошёл: 30 искусственных групповых задач, independent numerical optimum,
residual-policy тождество, nonadditivity, fixed ray и finite-tree Bayes/excess.
Первый toy запуск обнаружил недостаточную точность стандартного scipy xatol
(расхождение ~2.65e−13); xatol явно задан 1e−13, допуск тождеств не изменён.
Конкретные `budget_math.py`/`budget_run.py` проверены статически: исходные
M17 mask/weights, остаточные ratios пяти опор, четыре раздельных разбиения (включая future-target-date hindsight),
шесть явных DEV outer packet SHA до decoder, exclusive intent и выход.
Чистая parity `analyze()` на 17 искусственных именах с NaN ratio и ненулевыми
weights вне маски прошла; оба поля вне маски в расчёт не входят.
Никакие фактические deep/source/Y/forecast arrays этим review не читались.
Actual diagnostic требует отдельного root-разрешения после static review
его конкретного loader/формул; здесь нет новых fit/предсказаний/HP/допусков.

Финальный `BUDGET_READ_PLAN.md` согласован: exact6 outer/5baselines/30rows,
four nonadditive partitions, same frozen deep decoder; full packet decode
явно раскрыт, остальные поля не используются. Target-date oracle не runtime
action; нет новой модели, окон/HP, causal attribution или final-domain bound.
Math/static/pure ACK для root commit; фактическое исполнение остаётся root-owned.

## Actual independent audit (root execution)

После freeze `71e319925` root однократно исполнил независимый
`REVIEW_BUDGET_ACTUAL.py --actual-root-authorized` (21775): EXIT0/PASS.
Сверены все 6 packet SHA, 30 summary, 15160 групповых строк/полей,
overlap counts и фактическое соответствие origin/target clocks.
Proof: `REVIEW_BUDGET_ACTUAL_VALIDATION.json`; STOP/retry не было.
Этот verifier не импортирует primary budget math: групповой gain пересчитан
прямой суммой выигрыша оптимального постоянного log-action. Новых исходных
источников, fit, прогнозов или final данных не использовано.

Большая common-origin capacity остаётся hindsight резервом: она использует
по коэффициенту на каждый issue-day, а name-only лишь 17 годовых констант.
Разная гибкость/агрегация и будущие labels не позволяют приписать разницу
«общей информации». Совпадение origin/target gains проверено через actual
clock partitions, а не предположено как синхронный рыночный процесс.
Ни causal allocation regime/estimation, ни перенос на 2019 не установлены.

## Короткое дополнение: два закона и локальная иллюстрация

Новые абзацы §2 алгебраически корректны. Для μH>μL>0
DH−DL=(μH−μL)/f−ln(μH/μL); их пересечение — логарифмическое
среднее, строго между двумя μ. Слева активный DH убывает, справа
активный DL возрастает: это минимум максимального conditional excess,
а не установленная неразличимость реальных будущих режимов.
При вложенной информации и μJ=μI(1+η) тождество gain=E[−ln(1+η)]
верно; E[η|I]=0 убирает линейный член. RMS≈sqrt(2·gap) даёт
указанные округления .196/.267/.404 только при контролируемом остатке
Тейлора (малое отклонение/достаточный контроль хвостов).
Написанные caveats существенны: это не необходимый information bound,
не оценка эффекта источника и не новый численный параметр/результат.
Новых данных, кода или тестового framework для этого дополнения нет.
