# Run2 schema cause и минимальная правка, ещё не применена

Schema-only101source scan:101/101 содержат date/ticker/pos/g_close/cost.
Ровно2variations: исходные7columns безscale и8columns соscale. Значения
не читались scan, pyarrow.read_schema only; historical/U6/model rerun0.

Первый failing historical scope: cap122 uniqueorder opening1,
S4-D-p10-m4-L-own, ROOT docs/plany/trend/cel/<name>/daily.parquet.
Columns date,ticker,pos,g_close,g_next,cost,entries, types timestamp/string/double.
Недостающееscale не потребляется historical daily overlap/correlation.
Это schema contract helper, не ошибка реальной доходности/допуска.

Measured fake-only RED:1acceptedhistoricalfail+12pass0.38s; scale не
подставлялся. Current44 missing scale/g_next/entries по-прежнему rejects;
historical missing5required иnonfinite3required rejects. Нет modelimports.

Предложение: добавить отдельный private _historical_path(path), Arrowfilters
date>=2015-01-05,date<2021-12-31 и columns=['date','ticker','pos','g_close','cost']
ДОI/O. Сохранить pathgate/heldoutban,bounds,17coverage,duplicates,finite3.
Возвращать ровноэти5columns, безinventscale/defaults. Только historical()
вызывает новыйreader; строгие read_path/read(named/control/current44) не трогать.
У6formulas/threshold.99/ret_k exacttoken/EPS/finance не меняются.

Source/PINSrun2 byte-copies в schema_beforefix. До разрешения root+peer
не применятькод/не повторятьnumericalaudit.
