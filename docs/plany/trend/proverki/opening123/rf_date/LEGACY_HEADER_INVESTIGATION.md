# Run1 UNKNOWN: legacy index header

Investigation only. date_probe.py152ca94b remains unchanged. No CSV data
field, tail, financial hash, new probe or fake test was read/executed here.
Parent run1 result/current_ranges.json and log must remain immutable.

The contract is positional date index, not literal index label:
- a_itog_lib.py:193-200 opens each RF file with
  pd.read_csv(f,index_col=0,parse_dates=True), hence consumes column0 as date
  independently of that column's header spelling.
- stage5_msp.py:179-185 explicitly returns a portfolio indexed by date;
  :206-210 constructs it by groupby('date').sort_index(); :461-465 selects
  numeric returns and writes default to_csv(ret_path), preserving date index.
- stage5c_extended_portfolio.py:479-488 creates numeric-return DataFrame with
  all_dates_idx index and default to_csv. stage5d_extended_bcd.py:479-489
  explicitly set_index('date') and writes the same numeric return structure.
- Installed pandas source (not imported),
  /Users/nilysenok/Library/Python/3.9/lib/python/site-packages/pandas/io/parsers/python_parser.py:437-446,
  names an empty header field 'Unnamed: {i}', specifically 'Unnamed: 0' for
  index0. This explains the conventional legacy label after CSV read/write.
- Historical report122_result.json:1050 pins this exact relative path
  perstrat_daily_returns/MSP_A_std.csv to
  50c313b55f3126a76087404657bac561c66c3229f7eb0ba26f6127d81b8068f5.
  It does not record header text or prove today's file hash.

Conclusion: 'Unnamed: 0' is compatible with the EXISTING positional date-index
reader/writer contract. The exact historical transformation that gave this
file that label is not established by these sources, and no new claim about
financial bytes/current range follows. A date-only scan still validates every
token independently and stops before future bodies. This supports a narrowly
recognized legacy metadata label, not arbitrary headers or numeric contents.

## Proposed measured RED then minimal fix (not applied / NOT GO)

Independent synthetic fixture: header
Unnamed: 0,trading_ret,total_ret,excess_ret[optional exposure], followed by
accepted YYYY-MM-DD rows and a future row with poisoned unreadable body.
Current helper must reproduce UNKNOWN on this supported legacy label.
After fixing, accepted dates are BOUNDED and future date STOP occurs before
any numeric body access. Include missing-header future-first-row negative,
near-spelling unknown label, header cap and existing24 guards unchanged.

Minimal source proposal ONLY: recognized header labels add b'Unnamed: 0';
first-comma search bound increases5 to11 bytes so that this ten-byte label
can be recognized. Slice only first token, compare exact label, THEN inspect
metadata header rest<=256. A future first data row also has ten-byte token,
but its YYYY-MM-DD value is NOT a recognized header label, so it stops UNKNOWN
before newline/body access. Date-row scanner/cutoff/stats/inventory unchanged.

Actual retry requires separate parent GO after measured RED, source peer and
GREEN. Use NEW exclusive output path (e.g. current_ranges_retry1.json), never
overwrite current_ranges.json or original run1 log.
