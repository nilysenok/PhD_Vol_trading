# Offline README schema correction, без новой сети

Original STOP: source_alfred_bulk_pilot/download_metadata.json остаётся
passed=false с ошибкой explicit README vintage section required.
Его SHA, pre-fix contract SHA/ad4f871fb и opaque ZIP SHA закреплены
в input_bindings.json. Ни один старый response/raw byte не меняется.

Реальный ZIP5282B содержит README.txt1731B и
vintages_starting_2014-06-07.csv16959B. CSV header строго
observation_date,VIXCLS_20140607,VIXCLS_20180103. Rows не читались.
README footer: literal Vintage Dates Specified:, dashed separator,
2014-06-07/2018-01-03, dashed separator. File Created2026 и Current
в attribute history не относятся к перечисленным vintage dates.

Единственная checker-only правка contract.py: optional Specified в
anchored line heading, прежние exact2dates и все ZIP/header limits
сохранены. Transport/URL/session/payload/window/source values не меняются.

Сначала independent static review и synthetic, затем replay.py на ТОМ ЖЕ
opaque ZIP. Новая metadata записывается только schema_metadata_v2.json;
original false STOP не перезаписывается. --check только readonly replay.
Никакого HTTP/POST/numeric parse. Source/model admission false; actual
rows/window/NA/future-cells требуют отдельного offline parity grant.
