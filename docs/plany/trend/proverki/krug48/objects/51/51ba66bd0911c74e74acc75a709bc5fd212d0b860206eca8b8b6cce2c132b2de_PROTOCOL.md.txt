# Круг48: конкретное восстановление, не разрешение исполнения

POSTDATA техническое исправление. Старый RUN24 упал на девятом старте:
RSI100.00000000000001 вместо математических100. SOURCE35df/MF50db,
старый terminal=false и17 событий остаются неизменными. Никаких новых
параметров/целей/порогов/данных, clipping или epsilon. Ratiofirst SOURCEec40
прошёл narrow peer5450;195 production pure пройдены, fullcopy ещё обязателен.
Протокол и ownership принимаются ДО реализации recovery и нового modelGO.

## Сохранённое основание

ORIGINAL_FAILURE_SEAL.json SHA74f261cbd503138f0b4ed7222336916db6ec1c3c34fa41768a8cae5f1425a7a8
содержит hashes восьми native и снимки14 canonical документов ДО изменений.
Old terminal8d0b869f…: completed=false/frozen_at_failure=true.
Ledger0e9468a0…:9 started,8 completed,0 blocked; последний start не дописывать
задним числом как completed/blocked. Цены и показатели восьми не читались:
сделаны только byte hashes. Источник/ledger/native/oldruntime — read-only.
После canonical48.3 старые изменённые документы проверять по сохранённым
точным copies/aliases, прочие frozen файлы — по старым живым путям.
Не заявлять, что изменённый канон всё ещё совпадает с live MF50db.

## Минимальный SOURCE API

Producer работает только в новой копии /tmp/trend48_impl_rsi, сохраняя
ratio-only ec40 перед расширением. Один новый модуль cel_resume48.py:
1. resume_krug48(bundle,rate,previous,control_wr,*,recovery_plan,ledger,
   series_sink,log=print) — отдельный вход, не скрытый режим fresh24.
2. validate_composite48(outcome,names) — проверка двух настоящих ledger,
   native hashes и lineage, без доверия метке completed.
3. Из cel_run48 выделяется evaluate_pair48 для прежних row/stats/orig17
   выражений. Он не вызывает R13 и не сохраняет native. Fresh24 использует
   те же выражения, сохраняет старую строгую семантику и golden tests.
Saved loader/check/doc принимают явную composite-version через validator;
native24 версия не ослабляется. Нужны лишь точечные изменения run48,
select48/cmd48/doc48 и API.md; grid/параметры/старые financial helpers неизменны.

Composite outcome содержит declared24, completed_names/valid_rows и
blocked_points для прежних правил выбора; ОТДЕЛЬНО actual_started_events,
distinct_started_names, original_failed_attempts и source/input identities
обоих запусков. Unfinalized census по-прежнему не содержит completed.
Нельзя изготовить новый ledger с восемью фиктивными completed.

## Ровно8 reuse и16 реальных попыток

Новый exclusive OUT /tmp/trend48_resumed. Сначала byte-exact копии восьми
saved native и шести старых controls, sealed от записи. Загружаются обе
Wide через bounded derived reader; finite/date/scale проверяются снова.
Для этих восьми разрешены лишь прежние метрики и структурные book diagnostics;
никакого R13/нового денежного ряда/native_save. Старый teacher/reference
можно заранее получить отдельно как legacy control, не новый point trial.

Новый ledger содержит только оставшиеся16 имён в прежнем порядке, включая
повтор девятого. Started перед вызовом модели; terminal после finite+одной
записи либо настоящего typed refusal. Unrelated error снова abort.
Source/input snapshots и actual frame bounds отдельные и фиксируются послеGO.
А/В reuse допустим только при доказанной неизменности их code dependency
graph и одинаковых исходных данных; одного совпадения имени недостаточно.

При16 выполненных попытках:9+16=25 actual starts,24 distinct descriptors,
итог попыток2729+25=2754. Сейчас минимум2738; baseline2729 не переименовывать.
Сохранённые8 не прибавляются повторно, failed ninth не исчезает. При новом
частичном сбое считать реальные starts, не заранее25. Family допускается
только со всеми8 genuine dv/raw; incomplete UNKNOWN/K отсутствует, не0.
Выбор/оригинальные17/halves/next/K/У6/oldfloor и капитал не меняются.

## Ownership и проверки ДО нового GO

- Producer: прежние11 файлов corrected-copy плюс cel_resume48.py; только
  указанные recovery API/metadata paths, RSI-order и общее выделение row helper.
  Новые экономические формулы/параметры запрещены. Каждый файл≤500 строк.
- Runtime: /tmp/trend48_recovery_prepare; отдельные launcher/body/MF и OUT.
  Независимый DENY R13.wides13/wides_on и native_save для восьми reuse;
  M.bar_series запрещён в reuse evaluation после отдельного legacy warmup.
  Старый runtime/MF/OUT не редактировать. Без namespace/ledger-prefix подмен.
- Tests: отдельная POSTDATA recovery-copy; старые packs/FIRST не менять.
  До changed API producer — собственные fixtures composite25/24, failed9,
  nofakeprefix, copy/hash/path/clock bounds, partial-family и reused8 moneyDENY.
- Own numeric: новая копия с ratiofirst, затем отдельный composite bridge;
  воспроизводит counters/source lineage/neededness независимо, не по labels.
  Его финансовый audit — отдельное последующее GO, не действие recovery producer.

Порядок: принятие этого протокола → independent engineering expectations
до changed recovery API → реализация/peer/pure и новые точные SOURCE pins →
canonical запись/новый HEAD и metadata freeze → отдельный parent resumeGO.
Только после полного окончания — независимый численный допуск/отчёт/ROOT.
Сейчас implementation/data/model/resume GO этим документом НЕ предоставлен.
