# Frozen1734: независимый pure checker и routing review

PASS чистой подготовки после исправлений. R/V остаются NO-GO:
routing и исполнение не одобрены. Рынки/ворота/подписи/канонические
ссылки не использовались.

Подтверждено:31engine blobs дают полный808f99d77bea47deba25822e6a79ab3546e15157ddb0af54994767e1767090a8;
32engineclosure совпадает с d5eafd2bcf7ac9cb94a319ef27eddcce0c550e52ac5c8e21683491cd27afbb88.
Полный fixedpoint с auxiliary U/PF/tekst содержит35файлов.
Сохранённые13фактических localimports имеют реальные frozen paths/SHA.
Нативный fresh worker генерирует ровно15+6предзаданных описаний;
base d25323b9e92b479c,size0.74,K20 неизменны. Источник675b014…
проверен через git blobs, не исполнением стратегий.

Первый полный pytest:22PASS/2FAIL5.53s. Последующие targeted checks
подтвердили обход self-consistent snapshot и external bootstrap;
positive свежий worker на немутированной tmp-копии PASS.
Финальный личный pytest:27passed in10.36s,exit0;
строгий --verify-snapshot PASS31/32/35/21,market_calls0;
--validate-authorization вернул ожидаемый2,DENIED.

Дефекты переданы автору/parent до дальнейшего запуска:

1. verify_snapshot принимает manifest.engine_sha256='bad-sha',
   size=.5 и20neighbour_hashes, печатая SNAPSHOT PASS.
   Нужны exact constants и перекрёстные bindings всей метаинформации.
2. Worker импортирует c_dannye ДО SHA-проверки. Sentinelraise из
   изменённого tmp blob исполняется; согласованная подмена SHA
   в snapshot также не предотвращает исполнение. Проверять весь
   inventory/физические пути против trusted git/source anchor ДО import.
3. Bootstrap разрешает произвольный каталог с basename site-packages
   и пустой packages={}; sentinel из fake numpy исполняется.
   Нужны точный trusted external root, обязательные4origins/versions
   и metadata bindings до импорта сторонних численных пакетов.

Все три исправлены автором: git-anchored pre-import inventory/SHA/
physicalpaths, точные4external origins/versions без выполненияbody/.pth,
strict manifest/constants/crossbindings и anchor исходного03SHA.
27тестов включают реальные отрицательные мутации этих случаев.
Исходный03 не перезаписывался; его4metadataSHA совпали, три старых
wrapperbytes в fix_trace_01 проверены по исходнымSHA.
Manifest03SHA a30301ddcaac1156abefa8db1552637435aee67e7f465cd37fd3aca5cc218ccc.
Это post-verification старых артефактов, не одобрение старого bootstrap
или нового executor.

Fake signature/APPROVED поля пока никогда не дают исполнение:
подготовительный validator всегда DENIED, что корректно. Это
не реализация будущего verifier подписи. Empty реальный nonsymlink
__pycache__ допустим; файл/непустая директория/link/extra source
должны отвергаться. Snapshot03 и ранние01/02 не менялись checker.

## Routing: обосновано только как будущий отдельный контракт

D.vorota НЕ принимает kommit. Callback принимает U.ustoj/VO.otkryt;
gate context открывается после успешного commit. Native _kommit_git
ещё использует --no-verify и ROOT.relative_to; новый canonical
callback должен реально коммитить allowlisted lock-path без этогофлага.

Callback не решает __file__ ROOT/data/F_ZAMOK identity. До исполнения
нужно отдельно одобрить точное same-resolved-path routing. Сейчас
никаких links/.git/CEL routing нет и они этим review не разрешаются.
ROOT/SHA/global/modulecache patch и fake-success исключены.

Native U.ustoj жёстко вызывает15соседей и D.zagruzit. Для21 и
selected-only нужна отдельная orchestration: оригинальный _proverit
без изменений, проверка15+fixed6, затем21locks/commit/нативные
D.vorota contexts и bounded readers. Не вызов U.ustoj с ожиданием
автоматического расширения.

D.zagruzit/DV.zagruzit хэшируют целые файлы. Нужен предзаписанный
selected-only factory через native readers+sobrat_rynok: обязательны
dividends/index/rate, те же godna/date/DPS правила. None-dividends
молча обнуляет выплаты и недопустим. Ни normalization, ни real2015
изC103 сюда не переносятся. Перед V: R base+21/independent proof,
IRAO direct/ostalnye16 trace, подписанный immutable manifest,
канонический пропуск и проверенный commit всех21замков, TOCTOU/
failedcommit tests, отдельный allowlist результатов. Ни R equality,
ни найденный oldSHA не доказывают экономическую чистоту/V-equivalence.

Будущий njit(cache=True) может писать файлы, хотя pure import создал
лишь пустуюдиректорию. До R нужен отдельный синтетически проверенный
fresh isolated cache-path/режим (например штатный NUMBA_CACHE_DIR,
заданный до import), manifest policy/версий/артефактов и проверка
cold/warm эквивалентности. Кодовый frozen inventory не ослаблять:
cachefiles вне него, без links/source/ROOT/SHA/globalpatch и без
примеси старого пользовательского cache. Сейчас cache routing не создан.

Гейты закрыты3из3. Торговых попыток0; дальнейший R/V — отдельный лист.
