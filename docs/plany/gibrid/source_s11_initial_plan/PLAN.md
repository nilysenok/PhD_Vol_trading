# S11 source-only executable preparation

Поручение: один INITIAL_ANNUAL_PLAN_AS_RECORDED канал, точные шесть ранее документированных Fed URL; parser/collector/code-only до root freeze/grant. Изменений 841, данных торгов, модели или гиперпараметров нет. Новых HTTP при подготовке не было; предыдущая bounded web documentation разведка отражена в research_route_842/S11_SOURCE_DOCUMENTATION.md и не является загрузкой этого корпуса.

Файлы: CONTRACT.md, UNIVERSE.json, AUTH.json (false), guard.py, collector.py, transport.py, parser.py, text.py, toy.py, transport_toy.py и .gitignore. Новая root SOURCE_CODE_LOCK.json создаётся только после code review и связывает весь пакет/нормативные документы. Raw bodies/headers ignored; safe work/ артефакты после реального коллектора root коммитит только явным allowlist.

## Подготовительные команды без сети

`python3 -W error -m docs.plany.gibrid.source_s11_initial_plan.toy --check`

`python3 -W error -m docs.plany.gibrid.source_s11_initial_plan.transport_toy --check`

`python3 -W error -m docs.plany.gibrid.source_s11_initial_plan.collector --preflight`

При текущем AUTHfalse команда preflight обязана дать STOP_S11_NOT_GRANTED до transport/parser/body readers. Toy fixtures содержат придуманные HTML/даты, не взятые из реального корпуса; шесть документов и девять строк на каждом проверяют грамматику, date-only clock, следующий январь/февраль, неисполнение source admission, gate-before-OUT, full6 mock и сохранение попытки. Transport toy использует настоящий stdlib HTTPResponse над BytesIO fake TLS socket: ранний header cap, body cap/partial, known/unknown Content-Length, 302 без второго GET и сохранение raw/STOP; HTTP ноль.

## Root code freeze и отдельный grant

Root создаёт committed SOURCE_CODE_LOCK.json:

```json
{"scope":"S11_INITIAL_ANNUAL_PLAN_AS_RECORDED","files":{"relative/path":"SHA256"}}
```

Независимый committed code-review JSON содержит scope, code_review_passed=true и source_code_lock_sha256. AUTH меняет только root после freeze: read_allowed/network_allowed=true, code_lock_sha256=SHA(lock). Все bounds и запреты остаются прежними. Затем отдельный committed ROOT_SOURCE_GRANT.json:

```json
{"scope":"S11_INITIAL_ANNUAL_PLAN_AS_RECORDED","root_approved":true,"source_collection_allowed":true,"auth_sha256":"SHA(AUTH)","code_lock_sha256":"SHA(lock)","universe_sha256":"SHA(UNIVERSE)","independent_code_review":"repo-relative/path.json","independent_code_review_sha256":"SHA(review)"}
```

Guard проверяет worktree/branch, неизменные committed code/doc bytes, root grant и review bindings до импорта network parser. AUTH не должен входить в code lock: это отдельная авторизация, привязанная root grant к своим текущим байтам. Сам lock/review/root grant также не входят в files, чтобы не создавать циклический SHA. UNIVERSE/CONTRACT/PLAN и все runtime helpers должны быть в lock; caller membership обязательна.

## Только после root release

`python3 -W error -m docs.plany.gibrid.source_s11_initial_plan.collector --run`

Коллектор требует отсутствие предыдущих work/raw, пишет exclusive RUN_INTENT до сетевого кода. Перед каждым GET сохраняет REQUEST_N.json. Прямой HTTPS без перенаправлений/повторов/авторизации; все ответы/тела bounded. Status не 200, не HTML, oversized/truncated body, grammar/header mismatch → сохранённый STOP, без повторного запуска и без source pass. Уже полученные raw bytes остаются для аудита.

Успех пишет safe parsed JSON по плановому году и manifest с шестью byte hashes, counts, source_admitted=false/model_features=false. Это не feature API. Independent verifier затем проверяет шесть exact bodies/headers/парсер/строк/clock и сохраняет narrow source verdict; root отдельно фиксирует версии до любых признаков. Ни actual calendar, no-event, first-print, цены, RV/Y, модель, HP, fit или метрики не разрешены этим grant.
