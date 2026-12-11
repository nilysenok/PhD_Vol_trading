# S5/1734: отдельный own R22 orchestration codeleaf — DRAFT

Основание: parent поручил подготовить точный отдельный лист после личного
82 PASS (238.75 s), pure commit bfa50e5f2. Это задание на следующий кодовый
лист; сейчас создаётся только текст. Никакого R/V GO, active JSON,
input aliases, CEL, ссылок, пропусков, замков или .git-операций.
Author R22 ждёт готовности этого own orchestrator/authority CHECK.
Текущий `s5_1734_r_only_independent.py` historical CLI остаётся DENIED.

## 1. Владение и неизменные зависимости

Автор проводки c99_research, checker c100_102_audit. Автор не меняет тесты
и checker reference engine. Только четыре новых source-файла:

- krugi/s5_1734_r_independent_contract.py — schema/source/authority.
- krugi/s5_1734_r_independent_inputs.py — bounded selected-input pass.
- krugi/s5_1734_r_independent_evidence.py — payload/metrics/saved-only.
- krugi/s5_1734_r_independent_run.py — launcher/worker/scheduler/CLI.
- state/s5_1734_r_independent_author_GATES.md — авторское состояние.

Checker владеет новым tests/diap/test_s5_1734_r_independent_run.py,
state/s5_1734_r_independent_check_GATES.md и
krugi/s5_1734_r_independent_review.md. Parent отдельно разрешил checker-only
krugi/s5_1734_r_independent_check_fixtures.py: не production source_map,
но входит в test-proof closure. До кода — API и гейты.
Если четырёх модулей недостаточно при 500 строк/60 на функцию,
новый файл сначала явно добавляется в лист; не скрывать код в иных местах.

Не менять reference-файлы bfa50e5f2:
s5_1734_r_only_{independent,features,engine,money,metrics}.py.
Не менять старые пять author R_ONLY модулей, frozen prepare/contract,
старый test_s5_1734_r_only.py, synthetic helpers/proofs и pure03/trace01.
Исторические параметры, size=.74/K20, 22 полных описания и критерии неизменны.

Shared границы: проверенные frozen runtime/bootstrap, bounded read_*,
canonical normalizer/descriptor metadata и общие hash/fsync/artifact
примитивы. Можно переиспользовать r_artifacts.evaluate/verify_artifacts,
если payload и lifecycle сохраняют все требования ниже. Own торговые
решения, DPS mapping, деньги, metrics/W5/IRAO только из reference-кода.
Не вызывать native E._odin/E.poschitat/CP.schitat/I.v_dni/P.pokazateli
для own финансового результата; не читать author positions/childpaths.
Bootstrap может импортировать native modules; это не право их считать.

## 2. Закрытый stage contract

Отдельная strict schema: stage=R_ONLY, role=independent, новый run_id,
canonical gl3-v-diap root/branch, old revision675b014c58c5843ed1e50a19c22d2a11abac2409,
31 engine SHA808f99d77bea47deba25822e6a79ab3546e15157ddb0af54994767e1767090a8,
32 closure SHAd5eafd2bcf7ac9cb94a319ef27eddcce0c550e52ac5c8e21683491cd27afbb88,
full35 inventory, exact base+01…21/descriptors03 SHA, .74/K20,
17 фиксированных бумаг, M10/razrabotka/end=2021-12-30.
Окна включительные [start,end]: R2015–2021, R1 до31.12.2018,
R2 с01.01.2019. Annualizer включает обе границы; cutoff reader отдельный.
RAW warmup/carry/ставки/IRAO остаются frozen; C105 исправления не переносить.

Source map включает фактическое полное замыкание новых четырёх модулей,
пяти reference-файлов и используемых shared wrappers; frozen35 отдельно.
Не выдавать author seven-source map за собственное полное замыкание.
Goal CSV SHA/значения, R-only baseline28 provenance, packages/versions,
точные routes и independently pinned effective compiler context обязательны.
Synthetic cold fixture SHA — provenance калибровки, не R-input hash.
Настоящий selected-market SHA получается после разрешённого чтения.

Own OUT/config/proof/approval — отдельные, с новым физическим output/cache.
Own CSV строго docs/plany/diap/cel/prosmotry_s5_1734_frozen_R_independent_S5.csv;
author сохраняет prosmotry_s5_1734_frozen_R_S5.csv. Сейчас их не создавать.
22+22=44 actual callbacks; START/SUCCESS не две попытки.

Authority — отдельно parent-written committed JSON с config canonical SHA,
полными sources/allowed IDs/run_id/stage; внешний ожидаемый SHA и commit
не берутся из config. Не выпускать authority самим CLI. Author approval
не даёт own роль. Native author CLI продолжает запрещать independent.
Proof — отдельный committed artifact, его bytes/SHA проверяются отдельно:
существующий author authorize не читает proof.json. Не создавать
самоссылку на commit, содержащий сам proof: codeleaf commit предшествует
metadata commit, финальный approval commit передаётся извне.

## 3. Bounded input pass — закрыть фактический API gap

r_io.load_market отдаёт только market/proof. Он один недостаточен:
reference evaluator требует raw index_bars и selected dividends.
Новый inputs orchestration использует публичные read_prices/read_index/
read_dividends/read_rate за один собственный bounded input pass и
сохраняет выбранные таблицы до callback. Внутренние два decoder-прохода
закреплённого FD — проверка одного чтения, не новый strategy callback.

Возвращаемый payload фиксируется до кода:
`{market,index_bars,dividends,rate,goals,input_proof,selected_refs}`.
Market строится D.sobrat_rynok с явными div/index/rate. Reference получает
raw index_bars и выбранные DPS; собственно восстанавливает div/zapret.
Готовые native ind_izm/div/zapret не считать независимыми решениями.
Не вызывать load_market, а затем тайно перечитывать index/DPS ради gap.

Каждая выбранная таблица имеет schema/index/value digest и immutable
saved reference. Sources: те же22 routes, physical identity/FD/lease,
фильтры до dataframe/float conversion, selected rehash до/после;
end/None/дубликаты/foreign routes fail closed. Shared FD threat model
остаётся согласованным, без новых FS/sudo/security режимов.
Нативные ROOT/SHA/_nastoyashchie не патчить. Только fresh runtime35,
без CEL link; R cache новый пустой, synthetic bytes не копировать.

## 4. Scheduler и минимальные outputs

Каждый actual callback ровно один раз вызывает
`reference.evaluate_synthetic_or_selected(market,description,index_bars,normalizer,dividends)`.
START/fsync до любых его features, затем собственный summarize.
22 healthy calls,440 top-level childpaths; baseline check до единственного
terminal outcome. Baseline mismatch:1 ERROR,21 NOT_RUN без START/CSV.
Прерывание останавливает остаток; ошибка соседа сохраняется, не ретраится.
Фазы до callbacks имеют permanent phase failure с actual_calls=0,
traceback; не подделывать финансовые START. Completed/failed/claimed
OUT и direct worker replay не дописываются. Recovery только новый OUT,
новый run_id и отдельное parent решение, не новый параметр.

Сразу после callback, до comparison, сохраняются:

- Aggregate positions всех17 бумаг, f8 SHA и timestamps/right marks.
- Все20 child positions/corepositions/codes, raw/entry/level events,
  опубликованные reference admission tables и полные child descriptors.
- Aggregate perbar ledger, dni, weighted-child journal и reconciliation:
  главный net/fees из aggregate, W5 из child journal с долями .74/20.
- Own R/R1/R2 шесть/служебные метрики, годы, deviations/мера, W5/count.
- Own direct RAW IRAO decomposition и own relative boundary trace.
- Payload/metrics/inventory hashes, source/input/run/attempt bindings.

Общие input/derived tables можно хранить один раз по immutable reference
с SHA, включённым в каждый manifest. Не терять собственные arrays под
видом дедупликации. Book-only export через reference M.book по уже
посчитанным own positions допустим, явно обозначается и не создаёт ещё
одного strategy callback; повторять сигналы/исполнение ради отчёта нельзя.
Нет native full raw Sob: unavailable_public_API; own events и executed
transitions называются своими именами. Не выдавать их за native Sob.

Author comparison запускается только saved-only после сохранения всех
own результатов; отсутствие author JSON не теряет own artifacts и не
вызывает повторной истории. Перед own RUN parent подтверждает author
22 SUCCESS/artifact PASS и свободный heavy slot; до этого own RUN NO_GO.

## 5. CHECK-матрица нового листа

G1 Authority/schema: exact independent role/source closure; bad/missing
source, goals, descriptor/order/size/K/window/ledger/route/end, unknown/V
keys deny до numerical imports/FD. Config не самоподписывается;
wrong external SHA/commit/bytes/ancestor/role/proof crossbinding deny.
Readonly git metadata stubs в tests допустимы; настоящие подписи/git
мутации/active canonical approval-файлы и canonical aliases в тестах не создавать.

G2 Inputs: genuine tmp FD fixtures проходят те же read_*; index raw и
DPS передаются в reference (spy проверяет значения), None/foreign mapping
отказывают до sobrat/callback. Только typed selected tables, future-only
corruption не попадает в inputs; прошлые изменения меняют selected SHA.
Own mapping дубликатов/last_cum/правого края и prefix causality проверены.
Нельзя заменять этот G mock-таблицей с уже готовыми native div/ind_izm.

G3 Invocation/independence: mock schedule ровно22 ordered IDs и440 children,
одна reference call на центр. В actual synthetic integration отравить
native E/CP/I/P financial entrypoints: own callback всё равно проходит.
Новые файлы не копируют reference formulas и не применяют author positions.
Native normalizer/runtime/ETL остаются явной shared границей.

G4 Money/output: partial positions/fees/div/campaign + ненулевой netting,
weighted W5/cross-year metrics и RAW IRAO. Минимум один реальный callback
через новый orchestration сопоставлен с frozen reference golden; старые82
сохраняют полное всех22/math/activation покрытие без их изменения.

G5 Lifecycle: START перед reference, один terminal при baseline/financial/
KeyboardInterrupt/SystemExit; прежний SUCCESS неизменен после ERROR;
precallback phase failure не actual trial; claim/launch_failure/existing
OUT/fresh cache/import namespace checks. Никаких скрытых retries.

G6 Saved-only: callback/native-I/O poison доказывает отсутствие расчёта.
Пропуск hash/manifest/payload/metrics/child array, лишний файл/symlink,
identity/run/attempt/status mismatch, duplicate START, потерянный outcome
отвергаются. Author unavailable => explicit DEFERRED, own bytes неизменны.
Comparison читает own/auth saved artifacts только после собственного save.

G7 Parent: обе матрицы PASS, frozen refs unchanged,500/60, полный source
manifest/proof review. Только затем отдельная metadata подготовка/authority
и parent execution GO; это не часть текущего codeleaf.

## 6. Команды и статус

Постреализационный обязательный CHECK из gl3-v-diap (нового test ещё нет):

```sh
python3 -m pytest tests/diap/test_s5_1734_r_only.py tests/diap/test_s5_1734_r_independent_run.py -q
```

Планируемый CLI: --validate-config, --check-authority, --run,
--verify-artifacts, --compare-saved OWN --author AUTHOR и внутренний
fresh worker. Ни один новый флаг/команда сейчас не существует;
точные authority/RUN команды появятся только после реализации/API review.
Не заменять unavailable командами старого author CLI с иной role.
V-проводку/locks/propuska, пересчёт старых39 и иной отбор не реализовывать.
