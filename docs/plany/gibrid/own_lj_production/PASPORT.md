# Own-L_J annual production scaffold: только код и синтетика

17.12.2026. По поручению координатора после независимого dev parity
54/216/308040. Ни один actual final raw/source/target не читался.
Никакой новый final learner не выбран и не подставлен как identity.

## Реализованный backbone

- `own_lj_prod_state.AnnualState`: fit variance parameters строго до cut,
  полный state replay от первых22 при новом cut; затем online updates
  только новых личных raw RV до origin. Проверка неизменяемого raw prefix,
  запрет current/future rows и атомарное обновление state. Параметры frozen.
- `own_lj_prod_model.FrozenLJ`: coefficients T0/O/R и L_J fitted один раз
  на cut pure kernels прежних семейств. Query меняет только прошлый raw
  state/features. Cold/mask fallback прежние; sink получает свои forecasts
  до соответствующих labels. Нет closed-компонент или cache-as-input.
- `own_lj_prod_bank.TeacherBank`: независимые ветви full/T2019, immutable
  issued values с digest и model/state cut, targets отдельным receipt API.
  Quarter close собирает origin/i порядок, сохраняет Y/собственный past
  denominator. Cross-quarter и pending после закрытия не доучитываются.
  Невозможно reopened quarter, future receipt или teacher mutation.
- `own_lj_prod_driver`: fixed schedule809d9da7c. Full warm2015 кварталы,
  validation2016, annualJanY2017…25; T2019 warm2015…17 кварталы,
  validation2018, annualJan2019. Mature validation после фиксации правил
  попадает только в следующий annual fit. Внутри outer квартальные
  receipt batches пополняют будущую bank, текущие coefficients frozen.

Это только **own L_J backbone**. `provider.past(s)` должен возвращать
только реально доступные raw rows date<s; `provider.origins(q)` —
предписанный календарь; `provider.receipts` — проверенные личные Y_h/v_h
и received_at. Реальный source provider отсутствует. Реальная новая
процедура обязана отдельно реализовать registered adapter поверх L_J,
со своей квалификацией/источниками/прогнозами, без fake default learner.

## Semantic gate: сейчас обязательный STOP до imports

`own_lj_prod --preflight/--run` сейчас обязаны отказать:

1. HYBRID_COMPATIBILITY.json pending: §7 Г-006 и первоначальные Г001–Г005
   ещё не подтверждают final own-absolute при closed только benchmark.
   Техническая raw воспроизводимость этот вопрос не решает.
2. QUALIFICATION.json candidate=null/6of6=false: нет одного допущенного
   кандидата. Будущие шесть уникальных branch/h должны относиться к тому
   же candidate/rule SHA и иметь независимый qualification verdict.
3. FINAL_READ_AUTH false; source allowlist metadata-only. Raw final и
   weekly NFCI2020–25/future elapsed contract пока не допущены. OOS и
   переобучение closed components запрещены неизменно.
4. Реальных source/candidate module adapters нет. Даже после первых трёх
   гейтов требуется committed card/code/lock, bound code review, source
   admission evidence и adapters именно из code lock. Dynamic imports
   следуют **после** semantic preflight. Нет обходного CLI/env флага.

Текущая qualification/source JSON-схема — явный scaffold до реального
кандидата; это не сгенерированный PASS или scientific approval. Нужен
отдельный production протокол и независимый review до actual final.

## Уточнение по независимому static review до freeze

Preflight проверяет точный worktree root и gl3-v-gibrid до конфигурации.
Composition verdict связан с candidate, rule SHA и bytes evidence; ранний
qualification verdict — с candidate/rule и bytes decision artifact.
Independent code review обязан подписать не только code lock, но и hashes
всех четырёх QUALIFICATION/SOURCE_ALLOWLIST/HYBRID_COMPATIBILITY/AUTH JSON.
Смена flags или пути/диапазона не переиспользует прежний review.

Source admission должен быть отдельным независимым FINAL artifact с exact
requested scope и достаточным admitted range в **той же временной оси**
(axis/start/end). DEV2018 artifact и локальные final flags недостаточны.
Сами required scope/range/axis сейчас None: окончательный source-specific
production contract не придумывается. При missing metadata — STOP.
Для NFCI дополнительно нужен independently admitted future elapsed
feature contract с точным hash. Bytes source artifact привязаны к allowlist.

Изолированные fixtures временные, не scientific qualification и не fake
learner: composition pending, candidateNone/6false, отсутствующие adapters,
DEV-only/недостаточный/unknown range, changed rule/decision/evidence и
каждый из четырёх metadata hashes. Во всех отрицательных случаях dynamic
import запрещён sentinel. Положительная synthetic metadata fixture только
проверяет preflight и никогда не импортирует source/candidate module.
Реальная конфигурация не изменяется: pending/false/None сохраняются.

## Проверки сейчас

```sh
python3 -W error -m models_v2.gl3v.gibrid.own_lj_prod --self-test
```

Только искусственная панель: online XP против replay; unchanged parameters
внутри блока; future-prefix rejection без изменения state; новый cut
создаёт fresh state; frozen T0/L_J сравниваются с proved batch kernels;
immutable quarter teachers, crossquarter pending discard, branch isolation;
настоящий event driver на synthetic provider; blocked gate до import.

`--preflight` не читает market/source panels, но сейчас завершается
ожидаемым отказом composition pending. `--run` сейчас запрещён тем же
кодом, до reader import. Реального final запуска не было. Следующий
этап — независимая статическая критика scaffold, отдельно composition
source audit. Dev sealed52lock/outputs не менялись.
