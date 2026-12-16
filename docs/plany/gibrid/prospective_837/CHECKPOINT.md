# Продолжение Г-006: native weekly source 837

17.12.2026. Владелец требует продолжать до исходных целей без их
ослабления. Главная H152_P22 не менялась. Работа только в
PhD_Vol_trading_gl3v_gibrid; .claude/закрытые компоненты/диссертацию
не менять. Full/тест2019/OOS/R22/DM не открывать. Ранние development
ветви full/T2019 означают 2016/2018, не новый контрольный тест.
Root ведёт коммиты, реестры и counters; дочерний architecture не коммитит.

836 закрыт отрицательно: 756 ledger, независимые full chain/quality/
глубокие таблицы PASS, допуск 0/6. A хуже N 6/6; в 2016 цена полного
шага выше полезного направления, в 2018 само направление неверно 3/3.
Общий/private refit не даёт приписать всю причину одному calendar.
Wrapper 836 нельзя автоматически переносить на новый источник.

837 — отдельный native-only kernel Y/L_J_h без Y/B и второй головы.
Источник NFCI/ANFCI пока PENDING_MODEL. Архитектурный обзор и точный
NATIVE_DRAFT готовы; CRITIQUE_FINAL не нашла принципиальных блокеров,
разрешает только source/input/support ПОСЛЕ карты и source verdict.
Проект карты K840_krug837.md создан, ещё не зафиксирован root.
702 ledger при будущем выпуске (54*13, из них 270 новых), сейчас прирост 0.

Partial source допуск: immutable frozen153_manifest.json, SHA совпадает
с partial_snapshot.manifest_sha256. API конструировать ТОЛЬКО с этим
manifest_path; не default live manifest. Production interface.py
принадлежит archive_source, независимый source audit reserve.
Допустим общий metadata prefix Friday 2014Jan03–2015Jun12; более поздние
live keys не расширяют подпись. Source-model admission=false,
model_states() выбрасывает SourceNotAdmitted.

native_metadata.py читает только train_s/train_v/train_i/names из 835,
не r/Y/LJ values. Q1 cold 0; Q2: 16 имён × 37 rows / 8 Friday / 8 pair q,
IRAO: 6 rows / 2 Friday и не проходит заявленный минимум. Rank 4→6 у 16
относительно affine c не доказывает нелинейную идентификацию. q0 задан
median q 52 Friday 2014 до подсчёта и без Y; 104 source states сохранены.
Неполная коллекция — IncompleteCollection, не providerNA/fallback.

Pure queue837.py не имеет loader/scorer реальной истории. N/A/V/M/K,
q=tanh(index levels), c=older observation age/vintage age/elapsed,
одна ширина, prior 22, старый cap ±.5. M ESS/mass matching 831, K frozen q0.
Primary и independent review_837/pure.py синтетики PASS. Ни реального
fit, ни новых прогнозов/потерь 837 не рассчитывалось.

CHECK (модульный запуск, без sys.path костылей):

    python3 -W error -m docs.plany.gibrid.prospective_837.native_metadata --check
    python3 -W error -m models_v2.gl3v.gibrid.queue837 --self-test
    python3 -W error docs/plany/gibrid/review_837/pure.py

Следующий шаг: окончательная сверка карты, фиксация root. Источник
продолжает bounded 626 collection; ждать source verdict на все нужные
Friday. Только затем signed loader/support. В export дополнительно
сохранять mass/mu/cap всех 5 голов, исходные masks, s/v uniqueness,
двойной source/h join. Полная независимая выдача / 6 гейтов до quality.
Никакого shared ordinary или другой ширины после просмотра kernel loss.
