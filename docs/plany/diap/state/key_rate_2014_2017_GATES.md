# Key rate 2014–2017: read-only primary-source audit

G0 SCOPE FIXED BEFORE COMPARISON. Only repo rate source/schema/selection
code and rate rows through2017-12-31; primary CBR effective-date evidence
strictly2014–2017 plus initial level. No prices/strategy/Sharpe/V/holdout.
No source CSV/engine/C104 bound files/C105 changes or new strategy runs.

G1 PASS. c_dannye.py247–293 selects parquet date<=2017-12-17,
then bounded CSV. Calendar uses ffill inclusive, no backfill.
Read1069 bounded parquet date/value rows; CSV one eligible2017row.
G2 PASS EFFECTIVE SCOPE. CBR bounded HTML HTTP200/990rows and
2017 bulletin Table2.2 printed67/PDFindex68 received HTTP200.
All19 exact date-rate pairs independently matched PDF table;
initial2014-01-01 level5.50 confirmed by its covering period.
Web open bounded page failed; actual urllib HTML retrieval succeeded.
Three discrepant decision/effective pairs verified by full CBR releases.
Remaining decision dates deliberately NOT_AUDITED, not inferred.
G3 FAIL DATA / AUDIT COMPLETE. Three repo changes too early:
2014-04-25->04-28,07-25->07-28,12-11->12-12. Rate levels agree.
16other effective events PASS;7/1461calendar dates differ after ffill.
No correction applied. Only propose separately preregistered data layer.
G4 PASS. MD and20row CSV saved with URLs/retrieval dates/bounded SHAs.
CSV SHA188004d51c7e42a9e54adf57a92b72cee25620f03327cab964180e079bcd449b.
No market/strategy/Sharpe/V/holdout reads or source changes.

Owned outputs only: krugi/key_rate_2014_2017_primary.md/.csv and this file.
