# C112 — fresh semantic review, после completed freeze

**GO к root prereg и отдельному implementation design. Не GO к R.**
Проверены полностью финальные DRAFT344/research161 после author
completion; половинчатые версии не открывались. Ранний completed
пакет333/154 также прочитан полностью; B1 ниже исправлен до prereg.

Current SHA:
- C112.md cbdee0f906280372395c5e80888417f03728f0137e34ad89629f3aed830ac4d0;
- research49fd62c716d81b0a4a59d4f8241f6792d7ab0bcfcf4b01e6a52ad857e65e8a7a;
- FINAL1107e361f3e098c88d8b1951dc5d31760f44342388eb00f40f9fa4377e269eb1111.

## Находка и разрешение

**B1 CLOSED:** первый333-line текст явно проверял geometry только
SHAPE source/FULLBAR followup. Поэтому другие policies могли иначе
обработать source O вне[Low,High] или NaN/negative followup volume.
Новая общая§3 требует selected SOURCE OHLCV validation у всех6
ПОСЛЕ неизменного first-source burn/ДО dispatch; used CLOSED followup
проверяется ДО v0 skip/price-state. Bad=>ERROR, не rejection/replacement.
Clock-only expiry не читает ещё неизвестный HLC. Прочитана вся правка.
Открытых semantic blockers больше не нахожу.

## Causal и novelty вывод

SHAPE использует source closed B>0,D>0; FULLBAR — Low>=frozenL
ровно следующего raw бара, v0cancel; RETEST — отдельный closed<=L,
позднейший closed>L, v0skip без остановки session expiry. Frozen L,
source quota до фильтров, own next-open, no gap-price selector,
date/div/18cancel и B0 cap от actual entry причинны и однозначны.
WAIT не позиция; accepted pending не становится WAIT при expiry.

Definition-only C17s/70s blocks и C106§5 подтверждают раскрытое
родство: plain secondclose/strong dailyclose/two frozen contacts.
FULLBAR all-range и RETEST separate-closed sequence отличаются;
это3acceptance hypotheses общей семьи, не3новые премии/доказанная
низкая корреляция. Exhaustive99 novelty не установлен.
В заданиях видны прежний support111 и pre-count context/forecasts;
они не использованы для predicates/оценки alpha. Result-files,
supportCSV/raw/V не открывались, новых counts/fit/R нет.

## Воспроизводимые условные примеры, не fake qualification

Пусть valid SOURCE с frozenL100. Source O103,H104,L99,C102 даёт
B<0: SHAPE reject. Next closed Low101,C103,v>0 даёт FULLBAR accept,
а RETEST остаётся WAIT. Если вместо него closed C99, затем отдельный
closed C102, FULLBAR reject, RETEST accept. Это разные решения.

S6 followup[16:50,17:00),Low=L,v>0: close acceptance публикуется
до open17:00. Fill17:00 или gap-open17:40 допустим, несмотря на
window_end17:00; open18:00 отменяет intent без fee. Followup с
start17:00 уже не допускается. Bad HLC на open не читается заранее.
v0 bar сC<L не создаёт retest; для FULLBAR тот же v0 отменяет день.

## Гейты и следующая стадия

Шесть IDs/8callbacks14views, fit0/teacher0, соседи до12extra books
только survivors. Source110/A14/A20/Q0/units/rates/I/P/ST/fees,
mean17 включая inactive0, goals/PRIMARY и все primary/secondary
пороги/corr<.7/selection неизменны. Min1000 FINAL111 не обходится.
Broad-background идея остаётся отдельной future предзаписью.

Обязательны обе genuine SOURCE→actions→book pipelines, positive
cases для всех6, sparse/all-empty с непустым7-year calendar, полная
8/14saved parity, actual mutations, source/fact/environment freeze,
durable START/errors/exclusiveOUT и личный root CHECK. Это ещё
НЕ выполнено данным review. Четыре прохода: fullread; causal
timeline; counterexamples/novelty/gates; clean reread после B1.
Закрыто5/5 review gates. Только2owned prose; код/данные/коммиты0.
