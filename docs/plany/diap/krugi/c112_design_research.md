# C112 design research — definition-only, no execution

Scope: лист C112_DESIGN_20261211.md@de6daf56f. Три owned prose
файла; implementation/новые prices/counts/labels/fit/R/V=0.
FINAL111 и support gate не меняются. ROOT уже закрыл phase2111.
Известные Jan/Jul2015 support60/125 S5,66/132 S6 — только причина
не строить очередной sparse-only fitted head, не выбор по доходности.

## 1. Что прочитано и граница поиска

Полностью: задание, FINAL110/111 (из текущей работы), общие
_obshchee_C/C10/C11/C12; ключевые правила SOURCE/wholepaper/gates.
ZHURNAL, ownerreports, razbor, appended V/results, actual bars и
новые measurements не открывались. Ранние предсчётные листы сами
содержат прошлый context/прогнозные ожидания; полной R-слепоты
не заявляю. Эти числа не использовались для выбора112 predicates.

Metadata-only заголовки старых карт показали, что многие являются
post-circle сводками. Их разделы «что показала разработка», «счёт»,
«открытие», «итог» не читались. Названия/заголовки — не novelty proof.
Далее читались разрешённые предсчётные definition sections:

- C_KONTRAKT.md §2.2 и§3: native close-confirmed breakout/rebound,
  next-open, ordinary low-touch rebound. Не брать их за новые.
- C_KONTRAKT_DOP2.md §§1–2: vtoroe иfixed-clock vhod_s. Последний
  не требует нового closed price witness, в отличие от112 FULLBAR.
- C_KONTRAKT_DOP3.md §§2–3: volume/level families. Нет sourcebar
  body/CLV или full NEXT-bar Low>=frozenL как отдельного policy.
- C_KONTRAKT_DOP5.md §§4–5: M30 source aggregation иpartial exit.
  Это не один дополнительный closed M10 после native sourceID.
- C100.md S5-1…3/S6-1…3: volume-time blocks, old R2, profile POC,
  weighted median/volume anchor/directional VWAP. Иные источники.
- C101.md обе S5/S6 definition sections: CPR volume acceptance,
  corridor migration, VWAP path/prefix moments. Нет112 source+WAIT.
- C103.md S5-1 иS5-3: closed false-break round/S1 иblock-impact
  recovery. Related support/reclaim, иной level/source/timeout/exits.
- C104.md S5-1…3: confirmed fractals/P&F/swing ladder. Другая
  структурная история; postentry trailing не acceptance native source.
- C106.md §5 целиком: два resolved contacts frozen зоны иgamma;
  first initialization→above→inside→bounce, penetration cancel.
  Не выдавать это за новый generic «ретест» или повторный контакт.

Предсчётные задания проверялись только по hypothesis/definition
блокам, не файлам ответов аналитиков. Scope по именам:
C11s,C17s,C23s,C25s,C26s,C27s,C39s,C55s,C59s,C62s,C63s,
C66s,C68s,C69s,C70s,C71s,C72s,C73s,C75s,C77s,C78s,
C81s,C82s,C83s,C84s,C87s,C94s,C96s_setka_razrabotka.md.
Keyword scan был locator, затем relevant complete rule definitions
прочитаны; числовые прогнозы/контекст не основания нового выбора.
Не заявляется exhaustive search всех неописанных идей аналитиков.

## 2. Найденные повторы и изменения ДО DRAFT

1. C17s, «Что исследовать», S5: уже предложен «пробой R2 с
подтверждением вторым баром». Поэтому plain second close>L не
включён как новинка. FULLBAR требует Low>=original frozenL у
РОВНО следующего raw бара, positive volume иclosed availability.
Нельзя пропустить v0/missing-window бар до удобного подтверждения.
Это stronger all-range acceptance, не переименование delayed time.

2. C_KONTRAKT §3.5: pc>X,Low<=X,C>X — обычный подтверждённый
отскок. Wick-only retest/reclaim отвергнут как новый центр.
RETEST112 требует отдельный CLOSED<=L ПОСЛЕ native source и
ПОЗДНЕЙШИЙ CLOSED>L. Нельзя использовать sourcewick как touch,
создать второй native sourceID или обновить L по новому VWAP.

3. C70s definition «сильное закрытие на объёме»: положение close
в верхней доле диапазона ДНЯ, последний час/ATR/relative volume,
fixed evening time иtop3. SHAPE112 — только OHLC SOURCE бара,
B=C−O>0 иD=(C−Low)−(High−C)>0, native event/volume110 иB0.
Это частичный механизм strong close, но не exact counted policy.

4. C25s cross-family level filter, C55s второй ДЕНЬ подряд,
C59s relative market-volume, C62s sector-confirmation отличаются
информацией/clock и не являются112 extra CLOSED bar.
C73s extension profit, C66s morning crystallization — exit policies,
а не новое решение acceptance на SOURCE. Их не переносим.

В прочитанном definition scope exact equivalent оставшихся трёх
полных policies не найден. Это bounded statement, не доказанная
новая экономическая премия/исчерпывающая историческая новизна.
Fresh reviewer может указать exact prior; тогда заменить ДО R,
а не считать корреляцию поводом переименовать существующий вариант.

## 3. Почему именно эти causal правила

SHAPE проверяет поддержку исходного импульса до первого fill:
положительное тело иclose выше середины его range. Два strict
zero predicates, без деления наrange ибез fitted параметров.
FULLBAR платит одну наблюдённую свечу задержки за отдельное
доказательство, что весь её range держится над support. Не low fill.
RETEST покупает восстановление после закрытого возврата к frozen
уровню; пока движения только вверх — позиции нет. Не stop target.

Все решения используют только source/followup closed bars;
следующий open — исполнение, не элемент отбора. Все три могут
оказаться хужеB0/слишком похожи друг на друга; прежние gates не
меняются. Исходная перваяsource quota общая иневозрождаемая.
Новых source volume thresholds/уровней/stock selection/весов нет.

Thresholds0, next-bar count1 иmidrange geometry — авторские
natural definitions, не названные литературными оценками и не
сетка по наблюдённым новым результатам. Fit budget ровно0:
это не trained model, не cold fallback и не min1000 exception.

## 4. Clock решения, рассмотренный до записи

Подтверждающий бар имеет start в прежнем source window, той же
standard даты; его close availability<18. Истекает только WAIT,
а не ужеqueued intent. Intent может исполниться после правой
границы source window при дыре, но same date/<18, как110.
Нельзя вводить таймер window_end внутри ещё не закрытого бара
со start<window_end: его допустимоеclose сначала публикуется.
FIRST extra raw bar уFULLBAR один дажеприv0. RETEST v0неprice
event, но календарь/window expiry всё равно действует.
B0 cap от actual entry-date; время будущих trading bars неизвестно.
Actual full exit-date блокирует остаток дня. Поведение CLOSED/
pending/WAIT/open-position при raw date reset разделено вDRAFT.

Fresh review B1 до prereg уточнил общий used-bar domain: выбранный
SOURCE OHLCV проверяется одинаково для всех6 ПОСЛЕ source burn,
не как SHAPE-only фильтр/новый selector. Используемый CLOSED
followup проходит finite/coherent OHLC иfinitev>=0 ДОv0skip/
price-state; corrupt/NaN/negative=>ERROR. Clock-only expiry не
подглядывает вHLC ещё не закрытого/неиспользуемого бара.

## 5. Future broad background + native partial pooling

Только future proposal отдельной карточки, не centre112/phase2111.
Один заранее fixed11:00bar→11:10decision на ticker/date при реально
observed exact slot иобщих guards. Нельзя выбирать день/clock по
тому, появился ли позже native event или оказалсяли label прибыльным.
Whole B0 teacher, units/fees/rate/availability общие; entry clocks
меняют conditional horizon/exposure, exchangeability не обещается.

Если добавить native labels/несколько clocks того же stock-day,
это зависимый cluster. SUMweights(stock-day)=1, support minimum
считать по>=1000GENUINE UNIQUE stock-days, не по label rows.
Число native наблюдений отдельно; shrink native sufficient stats
к background prior — новая pooled population, не «native-trained
head1000» из1000клонов. Неподдержанный отдельный fitted head
по-прежнему не готов; no-model не обучение. Minima не уменьшать.

До такого future fit нужны отдельная prospective weighting/schema/
purge definition, независимые weighted knownanswers и metadata
supportgate. Сейчас ни population/count, ни labels/weights/model/
фреймворк для этой идеи не строятся. Это не спасение FINAL111.

## 6. Четыре прохода и состояние

1. Source/financial/gates111/110/task: наследование без I/P/ST redesign.
2. Definition screening: исключены plain second-close иwick-rebound;
   source/order/holding отличия от contacts/structural rules выписаны.
3. Clock defects: sourceIDburn, extra raw v0, source vs acceptance time,
   pending vs WAIT expiry, gap fill/no-level, frozenVWAP/actualcap.
4. Clean reread: ровно6science/8callbacks14view,0fits/teachers,
   deterministic neighbours иunchangedallgates; все proof requirements.

DRAFT не является разрешением считать даже development/support.
Следующий шаг — fresh complete semantic review/root prereg;
новых данных/кодалистов/фазы/R/V этим листом не открывается.
