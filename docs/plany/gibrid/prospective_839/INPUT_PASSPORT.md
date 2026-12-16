# К842: metadata-only caller 839

Основной код: models_v2/gl3v/gibrid/screen839.py.
Формулы/core/guard неизменны после ec24f1a1e. Caller ещё требует
отдельного static review, root commit и явного разрешения реального input.

Чистая проверка без архивных чтений:
`python3 -W error -m models_v2.gl3v.gibrid.screen839 --self-test`.
Проверены m8cold/m9/m17, асинхронный union D, центры, Helmert,
anchored rank0 для exact calendar confounding, gates3/4 и9/12,
response-free whitelist и guard-before-reader.

После допуска, только metadata:
`python3 -W error -m models_v2.gl3v.gibrid.screen839 --inputs`;
повтор `python3 -W error -m models_v2.gl3v.gibrid.screen839 --inputs --check`.
Ни одна из этих команд не выполняет fit или current quality.

Сначала проверяются exact54 имён обоих каталогов, независимые подписи
838 и whole hashes ВСЕХ metadata838/C838 файлов, затем разрешено чтение
только явного metadata whitelist. Сами C838 NPZ не открываются через
np.load: сохраняются immutable wholeSHA, signed forecast descriptor
и исходный индекс2 головы V. Поэтому beta/r/Y C не декодируются.

Результат — early_839_inputs:54 NPZ, manifest,918 personal,
54 block ranks,6 potential gates, verdict.json. Сохраняются source fields,
прошлые/текущие masks838, active centers/Helmert и полные SVD spectra.
Cold Helmert заполнен нулями, не неинициализированной памятью.
Global potential failure даёт STOP_BEFORE_ALL_NEW_FITS_AND_QUALITY;
даже PASS означает ожидание независимой проверки и отдельного fit freeze.

Первый pure-helper STOP был только дефектом lexical assertion:
подстрока solve( ошибочно совпала с Path.resolve(). Исправлено на точную
AST проверку call names solve/predict; модель/данные не менялись.
Реальные839 input/rank/r/Y до caller admission не читались.
