# Честный архив трёх diagnostic запусков — без моделей/рынка

1. Первый diagnostic импорт остановился на numba cache locator:
audit запрещал writes внеTMP, NUMBA_CACHE_DIR не был задан. Полный traceback
сохранён в conversation tool result; отдельного stdout logfile у этого
первого вызова не было. Исходный diagnose.before_cache_env.py сохранён.
До raw/saved market reads/render дело не дошло, ROOT report не менялся.

2. После задания TMP cache импорт остановился тем же locator error.
Причина уточнена: guard OUT оставался /tmp без resolve, а writepath стал
/private/tmp на macOS. Guard отвергал СВОЙ cache. Exact captured stdout:
diagnostic_attempts/run_retry1.log; старый скрипт before_resolve_fix сохранён.

3. До повторного render standard-library path_guard_proof показал
old_guard_accepts_tmp=false/fixed=true; только OUT.resolve исправлен.
diagnostic_attempts/run_retry2.log — successful saved-only render exit0.
Два чтения ticker-column сохранённой development series с Arrow upperbound
<2021-12-31 для неизменного dev_factor. Модели/rawmarket/gateReads=0.
Все root source/input/report SHA до/после exact. Установлена одна причина
stale report:8 provenance dict repr key-order, математических расхождений0.

Сами ROOT sourceDOC43/check/tests не правились. Изначальный завершённый
runtime_body/manifest после count не перезаписывались. Future isolated
runner должен сначала persist, затем DOC.build(full) без in-memory args;
для44 этот договор обязателен. Прилагаемый future_harness diff только
рекомендация следующему runner, не изменение архива исторического run43.
