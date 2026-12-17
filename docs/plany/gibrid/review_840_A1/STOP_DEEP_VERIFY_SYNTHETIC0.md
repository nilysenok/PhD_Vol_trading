# Verifier fixture representation correction

The added event-registry fixture first failed because it passed in-memory
integer by_h keys, while the actual verifier intentionally consumes JSON
string keys. No actual output/HEAD/Y/loss was opened. The fixture now performs
the same canonical JSON roundtrip as persisted outputs before independent
checks, retaining the original in-memory object for the producer fixture.
The initial shell sequence also wrote preparation metadata after that failed
command; that intermediate metadata was not a valid pure PASS and was not
sealed. It is superseded only after the standalone -W error fixture succeeds.
No primary code, scientific formula, tolerance or mask changed.
