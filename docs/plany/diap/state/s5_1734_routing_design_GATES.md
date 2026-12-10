# S5/1734 routing: архитектурный лист

Только zadaniya/S5_1734_ROUTING.md и этот state.
Реализация, ссылки, git/CEL/cache-мутации, рынок/R/V запрещены.
Снимки01/02/03, исходники и тесты не изменяются этим листом.

## G1 — Фазы и неизменный guard
CHECK: ручной semantic review разделов1,2,7; проверка корректности
границы полномочий prose не сводится к автоматическому тесту.
EXPECT: R_ONLY не создаёт V-пропуск, native _proverit неизменён,
положительный V-guard только после R-proof и отдельного решения parent.
EVIDENCE: разделы1/2/7 различают22R_ONLY и поздние21Vviews.
Parent подтвердил: native _proverit положительно требуется
только в V-stage; R_ONLY не создаёт propuska_ustoj/CELlink.
Вызовы nativeguard/market не выполнялись.

## G2 — Точный routing и reader
CHECK: ручной review разделов3,4 по frozen D/DV/IX исходникам.
EXPECT: file-level same-resolved data links, отдельный CEL-stage,
bounded prices/dividend mapping/index/rate, без whole-file hash/defaultNone.
EVIDENCE: разделы3/4 задают17file-level pricealiases+IMOEX+
ЦБ+steps+dividend (21),goalcopy и отдельно позднийCELlink.
Source review git675b: D.ROOT/RE.ROOT/resolve/_nastoyashchie,
DV.zagruzit wholeSHA и godna/date/ticker/dps mapping,
IX.chitat bound, D.stavka effective steps и sobrat_rynok Nonefallback.
Текста утверждения о готовом identityproof нет: purefixture
обязателен до R, aliases/данные не создавались/не читались.

## G3 — Исполнение и учёт R
CHECK: ручной review раздела5.
EXPECT: baseline+21=22Rcalls, K20/size0.74, independent book,
IRAO direct+indirect trace, без выбора по R и подмены raw-контракта.
EVIDENCE: раздел5 фиксирует22orderedcallback и отдельные22
independent,START/outcomes/CSV count,baseline equivalence1e-6,
20weightedchildren/nettingproof,IRAOcarry+ostalnye16 trace.
Ошибки дают actualcalls/NOT_RUN,не fake22 или исключение соседа.
Ни одного финансового callback этот лист не выполнял.

## G4 — Numba cache и чистые тесты
CHECK: ручной review разделов6,9.
EXPECT: isolated cache до import, cold/warm synthetic proof,
полная matrix negative tests до маршрутизации и истории.
EVIDENCE: раздел6 задаёт NUMBA_CACHE_DIR до import,fresh cache
вне35sourceinventory,cold/warm только синтетический proof,
separate fresh author/independent Rcache. Раздел9 перечисляет
положительные и mutationcases для readbounds/routes/guards/cache/
денег/approval/commit/TOCTOU. Реализация и тесты не писались.

## G5 — Commit/failure/immutable evidence
CHECK: ручной review разделов7,8.
EXPECT: настоящий callback без no-verify, canonical21lockcommit
до V, при сбое/rollback ни чтенияV, ни автоматического удаления/повтора.
EVIDENCE: разделы7/8: native _proverit безpatch,15+6checks,
21canonical locks fsync,реальный callback без--no-verify,
commitblob/ancestry/diff-tree/pathallowlist ДО D.vorota/reader.
Любаяошибка/rollback=BLOCKED_NO_V; partiallocks сохраняются,
автоматического reset/deletion/retry нет, recovery отдельныйleaf.
Git/journal-операции не выполнялись.

## G6 — Архитектурная полнота и границы
CHECK: перечитать весь контракт против задания parent и
krugi/s5_1734_frozen_review.md; ручной экспертный проход.
EXPECT: конкретные input/config/allowlists/permissions/outputs;
ни одна предлагаемая команда не выполнена, дальнейшее действие — review.
EVIDENCE: весь контракт перечитан против parentзадачи и
s5_1734_frozen_review.md. Уточнены R-only отсутствиеCELlink,
nativeV-onlyguard,числоваясемантикаgodna и сохранениеduplicates,
identity доimport поmanifest и послеimport поnativeконстантам.
Размер документа после правок меньше500строк; код не создавался.
Все6author-designгейтов закрыты. Fresh architectural review
c100_102_audit: GO отдельному R_ONLY codeleaf,не execution/V.
Reviewer gates3/3;проверенная версия контракта463строки,
SHA6e615575b5d684a509f695537b6ef750c45049f821f7c382396afa3b6974a44d.

## Уточнения fresh review (без реализации)

Baseline equivalence теперь внутри evaluate до единственного
terminaloutcome: mismatch=одинERROR/EQUIVALENCE,не SUCCESS→ERROR;
21NOT_RUN не дают START/CSV и не являются попытками.

Path-only17fileloop не обеспечивает обещанную per-open границу.
Уточнён только I/O: FDpinning на approvedcanonicalinode с fstat
ДО contentread;Arrow/CSV читают тот же открытый объект без reopen.
Aliasrepoint послеopen не переключаетFD;доopen — mismatchотказ.
Наш pipeline не пишет raw;projectleases и fstat/selected-content
checks до/послечтения обеспечивают воспроизводимый actualinput.
Изменение отказывает ДО terminalSUCCESS. MandatoryFSsnapshot/sudo
не требуется;noncooperating inplacewriter+подделкаmetadata вне гарантии.
Native guards/_chasy/sobrat_rynok/денежныеоператоры не меняются;
FD-I/O обязан пройти synthetic equivalence с nativepathreaders.

NUMBA доimport: exact allowlist толькоCACHE_DIR иDISABLE_JIT=0,
неизвестные/изменённые inherited NUMBA_* иconfigfile запрещены.
EffectiveCPU/compileroptions проверяются ДОcompile,не только
логируются;безJITfallback/выбораtarget. Cold/R толькоemptyfresh,
единственный nonempty exception — syntheticwarm с ровноhashed
coldoutput того жеfixture/source/libs/CPU;финансовые22не греются.

E._odin tuple не содержитrawsignals:collector сохраняет выполненные
переходы/сделки/причины иtablica. ДляIRAO internalfeatures — отдельный
pure deterministic feature_trace на тех жеinputs/nativeSRфункциях,
с собственнымprovenance имаркировкойнефильтрованныхrelativeevents,
без повторногоE._odin/финансовогоcallback/новыхпараметров.
Явнаяschema: raw_potential_sob=null,
raw_sob_status=unavailable_public_API. PureSRfeature namespace
не подменяет недоступный rawSob полной стратегии;executed
positiontransitions не объявляются rawsignals.

Healthy stage по-прежнему22author+22own/440childpaths на fixedbase+21.
Всеформулировки вразделах4/5/6/9;ссылки/FD/cache/code/R/V не создавались.
Финальный architectural GO отдельно для R_ONLY codeleaf получен
отc100_102_audit;R-execution иV-stage этим review не разрешаются.

Дополнительное source-only evidence для будущего FD-adapter:
установленный pyarrow/parquet/core.py read_table1831–1899
передаёт source вParquetDataset;его __init__1337–1427 для
не-path-like source использует single_file=path_or_paths и
make_fragment(single_file,filesystem),с filters_to_expression.
Это поддерживает fileobject-план без pathname reopen;spyfixture
на фактическоеотсутствиеreopen всё равно обязателен доR.
Читался только текст установленнойбиблиотеки черезstdlib,
не исполнялся Arrowreader/Numba и не открывались marketFD.
