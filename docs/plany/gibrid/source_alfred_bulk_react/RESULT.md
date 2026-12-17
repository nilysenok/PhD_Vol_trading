# React UI: опубликован path /series/downloaddata

Единственный ordinary GET точного first-party script из сохранённого HTML:
HTTP200,2808874bytes, SHA256eee05bbaa511a9021929c1f16e0b0d25291354b666ff412548051b8beb4530a6.
Budget5MB/30s соблюдён, auth/challenge/oversize/redirect не было.
Raw JS/headers только ignored local_raw; script не исполнялся.

Static metadata-only инспекция выявила literal path:
`/series/downloaddata`. В том же ограниченном download context присутствуют
имена href,series_id,seid. Значения query/snippets не выводились.
Context fingerprint и field/path metadata в context_fields_offline.json.
Это другой path, чем прежний presumed /downloaddata с404; старый404 неизменен.

UI identifiers также содержат download-data-all-vnt, download-data-csv,
renderVintageSelectDates,vintageSelectDate,vintageTextDate,vintage_date,
handleChangeVintageSelectDate/handleChangeVintageTextDate. Форматы csv/xls
встречаются в UI; их наличие не доказывает конкретный request contract.

Первый консервативный literal extractor не распознал route; отдельный
offline metadata pass по ТОМУ ЖЕ телу сохранил path/nearby field names
без minified snippets. Никаких дополнительных HTTP это не потребовало.

Public UI таким образом содержит отдельный download-data path и vintage
элементы; нормальный anonymous multi-vintage submit/export ещё не проверен.
Не установлены form method/payload, runtime restrictions, output semantics
или limits. Ни этот endpoint, ни другие UI/third-party assets не вызывались.
Query values/ключи/токены не выводились; form submits/data exports не было.
Collector/recovery/839/840 и предыдущие source evidence не менялись.
