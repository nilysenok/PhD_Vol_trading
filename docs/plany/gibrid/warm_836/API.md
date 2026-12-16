# API подготовки 836

Владение: warm836.py и warm_836/*. Здесь нет kernel, nuisance H,
native solver или прогнозных потерь. Они принадлежат основной реализации.
Порядок горизонтов в третьей оси всегда **(1, 5, 22)**. Y — RV отдельной
личной будущей сессии, не сумма будущих RV.

## bank(tag, cut)

tag — full или T2019. Источник физически ограничен frame.date < cut.
Expanding joint bank начинается 11.07.2014 и имеет одну маску всех 17:
origin присутствует, 22 прошлые RV положительны и не пересекают дефект
IRAO 20.01.2015, source известен, все три Y проходят trainmask и
s < v1 < v5 < v22 < cut. Маска не разделяется на личные банки.

Возвращается словарь:

- names: (17,), s: (n,), B: (n,17), Y и v: (n,17,3);
- raw_path и a: (n,17,22), oldest→newest;
- a = sqrt(22) * raw_path / sum(raw_path);
- ready и origin_recorded: (n,17), history_first/last: (n,17);
- source-поля ниже, q: (n,), c: (n,4);
- candidate_s, candidate_mask, candidate_reason: полная опись отбора;
- cut и bank_hash: детерминированный content hash с tag/cut.

Начальный bank('full','2015-01-01') даёт 83 origin и три capture.
Причины отклонения объединяются через |, принятые обозначены ACCEPT.
Это не самостоятельные прогнозные результаты.

## query(tag, origins, frame=None)

Возвращает только утренние входы, без Y/v/отбора по будущим меткам.
Пригодность пути ready зависит строго от RV до origin. Если пути нет,
a/raw_path остаются NaN; B использует прежний положительный past fallback.
Без положительного прошлого B остаётся NaN.

**origin_recorded — диагностическое поле.** Его нельзя использовать
для утреннего H-known: наличие сегодняшней закрытой записи утром
неизвестно. Физический replay frame < origin меняет это поле, но
сохраняет B/a/ready/source. Не связывать H-known с холодным native fit.
frame предназначен для физической проверки префикса.

## states(origins)

Плоские source-поля: source_known, source_level, source_row_age_days,
source_capture_utc, source_capture_local_date, source_last_row,
source_sha256. q и c определены по К839. Неизвестные уровень/возраст/q
остаются NaN; known=false требует родительского fallback, а не fit нулей.

Используется последнее проверенное тело с московской календарной датой
capture строго раньше origin. Берётся только последнее положительное
значение тела, без ежедневного backfill. states() без аргумента сохраняет
старый metadata-интерфейс списка версий. Кэш тел неизменяемый.

## Детерминированное доказательство

save_bank(tag,cut,check=False) пишет NPZ и JSON в собственную warm_836.
check=True заново строит массивы и сверяет байты; все поля NPZ читаются
без pickle. Main может экспортировать возвращаемый bank самостоятельно.
Hash не заменяет независимую проверку источников и календарей.

CHECK:

```sh
python3 -W error -m models_v2.gl3v.gibrid.warm836 --check
python3 docs/plany/gibrid/warm_836/synthetic.py
python3 -W error docs/plany/gibrid/warm_836/check_api.py --check
python3 -W error -m models_v2.gl3v.gibrid.warm836 --bank full 2015-01-01 --check
```
