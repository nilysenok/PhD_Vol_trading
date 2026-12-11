# RF boundary: source/metadata review and proposed probe

Task: establish whether fullcopy report RF/anchor readers reach heldout data.
No numerical jobs, CSV data rows, hashes of return payloads, imports, models,
strategy returns or actual probes have been executed in this review.

Observed source:
- chest_lib.kr_diss -> a_itog_lib.implied_rate reads all matched CSV rows,
  without an intrinsic date cutoff. Exact 1240 matched paths are listed in
  exact_csv_paths.txt, obtained from filesystem names only.
- The three directories are under the trend copy's
  moex_volatility/results/final/strategies/msp: perstrat_daily_returns,
  extended_daily_returns, bcd_extended_daily_returns.
- stage5_msp.py:50, stage5c_extended_portfolio.py:58 and
  stage5d_extended_bcd.py:70 all declare OOS_YEARS 2022..2025.
- A_ITOG.md:75 describes the same 1240 saved series; :130-133 states that
  dissertation RF ends 2025-12-30. Its :19 records historical aggregate
  SHA edd8268a397a423805e4d7d373a78d23dc5c653068dc69c8dcd973a09f27107e.
  This is historical range evidence, not a verified hash of today's files.
- None of these return CSV paths is in full manifest protected4386 or its
  accepted five raw_input_stats entries. No current-payload range attestation
  was found. Consequently source-only evidence does not close actual bytes.
- cel.py:60 anchor is docs/plany/trend/a_sprav/baza/daily_positions.parquet.
  chest_lib.read_pos:287-289 explicitly requests AI.END1=2025-12-31;
  AI.read_v4_positions:63-66 pushes upper <=2026-01-01 into Arrow, then
  selects <=2025-12-31. Thus heldout March..November2026 cannot be loaded.
  Anchor is also absent from protected4386/accepted5; its old manifest pins
  SHA8c45250e1b725a3e01a98a4301b1e71d30cfae1bdfa55af91b9a0f1816b23b7d,
  but old manifest cutoff2026-02-27 is not an actual max-date certificate.

## Proposed metadata-only probe; NOT AUTHORIZED / NOT EXECUTED

1. Freeze exact_csv_paths.txt and stable stat tuple for each file before/after.
   No file-content hashing. Reject inventory changes or stat drift.
2. FIRST read the first header token through its delimiter, bounded to the
   date/index token width. Require `date` or the known empty pandas index
   under the authoritative generator contract BEFORE searching for the row
   newline or slicing the remaining header. Otherwise UNKNOWN immediately.
   Root explicitly permits a metadata-only exception: after that token check,
   read ONLY the first header line, at most256 bytes, to verify the known
   numeric-column names. Never slice a256-byte prefix that includes data.
   Missing header plus a future first data row must not materialize financial
   payload as a supposed header. Header names are metadata, not return data.
3. Use a byte-stream scanner, not readline/csv.reader/pandas, to read ONLY
   the first date token on each physical record. Stop at comma before parsing
   or retaining any numeric field. If token >2026-02-03, STOP entire probe
   immediately, leaving remaining numeric fields unread/unparsed.
4. For accepted dates, skip the rest of that record without decoding/parsing/
   retaining it; no seeking to tail, no return values, no strategy load.
   Unknown quoting/newlines or malformed/date-order tokens => UNKNOWN/STOP.
5. Output path, header/date-column proof, first/last accepted date, row count,
   bounded/UNKNOWN/STOP classification and before/after stable stats only.
   No return payload or new financial aggregates.
6. This scan attests date range of stat-bound current files only. It does not
   create a SHA-bound financial certificate; no full payload hash is allowed.

Access proof concerns logical API access/decoding/materialization. mmap OS
page faults/prefetch and C vector loads are not physical page-isolation proof;
no stronger physical guarantee is asserted by this probe.

Gates: source chain PASS; exact pathname inventory PASS; historical date
evidence PASS; actual-current CSV date boundary OPEN; probe execution NOT GO.

## Prepared helper and access proof (source only)

Prepared: /tmp/trend_rf_boundary_review/date_probe.py. No execution, import,
AST parse or test has been performed. Independent source/fake review is pending.

The mapping is lazy read-only mmap, not pandas/read_csv/readline/full slicing.
Only the bounded header and ten-byte date token are sliced/materialized.
The comma search is bounded to the first11 bytes of a record and thus cannot
inspect a valid numeric body. The date is checked against cutoff before any
search in that record's body. A future record stops the whole probe immediately.
For accepted dates, mmap.find finds newline and forbidden quote bytes without
slicing, decoding, retaining or numerically parsing the body. Kernel readahead
may map/cache pages containing other bytes; this is not a claim that physical
I/O reads only ten bytes, but a precise claim about logical field access.
Whole-file payload hashes are never computed. Stat tuples omit atime.

Known writer contracts: stage5_msp.py:396-400 and461-465 select and rename
three numeric return columns then default DataFrame.to_csv; stage5c:479-488
and691-698 create numeric three-return/exposure columns with date index;
stage5d:479-489 and594-604 do the same, one path names index 'date'. Thus accepted
headers are exactly empty/date index plus trading_ret,total_ret,excess_ret,
optionally exposure. Unknown header, quoting, malformed/unsorted/duplicate date
or missing physical newline returns UNKNOWN and halts. Financial contents
are neither validated nor read as numeric fields; range evidence is separate.

Future command, NOT GO until root explicitly authorizes:

    PYTHONDONTWRITEBYTECODE=1 python3 /tmp/trend_rf_boundary_review/date_probe.py --go --output /tmp/trend_rf_boundary_review/current_ranges.json

Output is exclusive and under /tmp. All1240 inventory names/stable stats are
checked before and after the entire probe, including earlySTOP. Unknown/STOP
exit2, all1240 bounded exit0. No ROOT writes and no strategy imports.
