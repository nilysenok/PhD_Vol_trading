# Interrupted legacy CHECK — conservative accounting

Root reported PID4984 running `python3 scripts/diap/c.py --check`.
It was terminated by root with TERM, exit143: CHECK_INTERRUPTED /
CHECK_FAILED, never PASS. Empty buffered log does not reveal the exact
number of started or completed registry calculations. No reconstruction
of progress or market calculation was performed for this incident.

The command is not artifact-only. Callpath:
`c.py.check -> c_progon.sverit_reestr -> schitat -> dvizhok.poschitat`;
`_rynok -> c_dannye.zagruzit('razrabotka', ..., kesh=True)`.
Every registry row with current `sha_koda` and a matching normalized
descriptor hash is eligible. Old SHA/hash-mismatch rows skip R.
It later also verifies saved opening day books; that is a different
operation and does not establish that the earlier R loop completed.
This introduced a fourth historical CPU load beside R22 independent,
C107 author and C107 independent, against cap3. Root TERM restored
the observed load from4 to3. Frozen source/tests were not changed.

Metadata-only snapshot:1922 registry rows; current SHA185 rows,
all185 descriptor hashes valid: S5=112, S6=73, unique hashes185.
Current sha_koda:
c14f82cb9cab3950e1f524f330c825d4f89d7c6fa640b12366148743c78e1e91.
Registry SHA256:
855b464be0a7b043ef1cf9acc30aee61c16602b681806c2769d8a510fbf26dea.

By explicit parent decision the entire eligible set is charged as an
UPPER BOUND, not actual started calls, successes or new hypotheses.
Existing `chitat_prosmotry` counts rows in the following separate files:

- cel/prosmotry_legacy_check_bound_20261211_S5.csv:112 rows;
  SHA256 2e41d23c73ea17635f5289823667fe8ca7ce14a340d0cfa70cbb5f30a2a92260.
- cel/prosmotry_legacy_check_bound_20261211_S6.csv:73 rows;
  SHA256 cfebf06586c1a5e6169e1e6b64b054e9f665ebcca316a932f5e569b54744cc7c.

READ schema is unchanged; metrics are empty. Every row identifies the
registry number/hash/SHA, PID/exit and unknown actual progress. Files
were created exclusively and fsynced, without replacing existing files.
Observed prosmotry counts before/after were S5 8843->8955,
S6 10507->10580; other46 unchanged. Thus own N_R increment112/73,
N_V increment0. Concurrent genuine START may change later totals.
This intentionally overcounts repeated validation conservatively for
N/DSR; it does not claim independent new scientific hypotheses.
No DSR/report regeneration, markets, fits, R/V strategies or tests
were run during metadata accounting. Root review/commit pending.
