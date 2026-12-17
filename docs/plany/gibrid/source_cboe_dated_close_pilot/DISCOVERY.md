# Official artifact discovery, no CSV requests

The official VIX history page links the current VIX daily history artifact and
labels its data as daily closing values. Its HTML was fetched as a documentary
page; only artifact links were extracted, without opening any CSV.
[Official historical-data page](https://www.cboe.com/tradable-products/vix/vix-historical-data)

The official VIX3M index page embeds the corresponding current history CSV URL.
Its description explicitly dates the VXV-to-VIX3M ticker change to 18 September
2017. This establishes the ticker bridge; it does not prove that methods and
numerical values were unchanged over time.
[Official VIX3M index page](https://www.cboe.com/us/indices/dashboard/vix3m/)

Both exact artifact URLs use the official cdn-api.cboe.com daily_prices path and
are frozen in DISCOVERY.json. No currentquote dashboard/table API or data vendor is
used. Documentary raw HTML is retained locally/ignored; its SHA and URL/alias
extractions are public. The index-page HTML remains otherwise opaque, and no quote
fields from it were displayed or interpreted.

The pilot's DATE,OPEN,HIGH,LOW,CLOSE schema and MM/DD/YYYY format are strict
candidates, not claims that a CSV header has already been read. The authorized
pilot will accept exactly that schema or STOP; it cannot switch endpoints, choose
an alternative header, retry or fetch a third artifact automatically.

The dated 2013 live-index release supports VIX/VXV existence before DEV2014.
Earlier rows in a current history file do not independently prove live publication
and may include retrospective history. The 2014 VIX method change and current
Cboe EOD correction policy remain explicit source qualifications. The two requested
objects are current canonical dated-close snapshots, never first-print archives or
repairs to ALFRED's failed vintage/cross-interface tests. Data/model admission stays
false. The accidental search snippet exposure is separately recorded.
