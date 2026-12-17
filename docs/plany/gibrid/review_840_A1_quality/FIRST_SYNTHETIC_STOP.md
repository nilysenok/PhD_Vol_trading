# First pure checker stop

Initial parity checker zipped expected insertion order (full, T2019) against
Pandas sorted output (T2019, full), producing a 4 versus 12 quarter mismatch.
No data or primary mathematical defect. Corrected checker to join by the
explicit (branch, h) identity. No model thresholds or source values changed.

During parallel preparation, loader fixtures first lacked the newly added v/end
fields and stopped with KeyError before any actual read. Added invented target
dates/end to the toy packet and negative immature/date mutations.

A fake guard fixture initially lacked source_path/source_file_sha256 while
primary preparation added a source opaque SHA check. This metadata-only
KeyError preceded all source reads; the invented permit was completed.
