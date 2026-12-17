# Concrete CBOE DEV pair source API, preparation only

Only the exact validated VIX/VIX3M canonical snapshots, source rows and
query origins2014–2018. Origin2019+ is typed STOP, even if an old quote
could be selected. No retrieval/network, ALFRED repair, log/ratio/rescale,
normalization, model parameters, RussianY or forecast input here.

D=origin−2 calendar days. First select each series' latest row<=D regardless
of value status. Standing logical interval is [D−21,D]:21-day difference,
22 possible civil dates. A stale latest row is unusable, never replaced by
an older positive row. The same applies to missing/nonfinite/malformed/
zero/negative latest rows. Pairs use both positive finite latest rows with
SAME observation date; never search for an older common date.

Unusable states retain individual source status, selected date/age/rawSHA
and finite zero/negative category. They return NO pair values. No row in
the registered2014 prefix is not a claim of no pre2014 source history.
Early windows extending before2014 are explicitly PARTIAL_REGISTERED_PREFIX;
a known later row may be selected, but no complete earlier window is claimed.

Snapshot/current EOD history may revise. Exact version hashes are mandatory;
this is CANONICAL_DATED_REPLAY_ASSUMPTION, not first print, correction-delay
bound or machine receipt evidence. The logical clock is end ofday t+1,
strictly before midnight and09 on t+2. No price may be supplied by a newer
snapshot under an old permit. Original ALFRED failures remain unchanged.

Actual loader requires a NEW model-DEV-source root grant, independently
completed numeric CLOSE validation and code/source hashes BEFORE body reads.
Default MODEL_READ_AUTH false. Prior source-validation permission is not a
model-source grant. Future caller can obtain only typed PairValues; no
learner/transform/model/final permission is implied. Pure toy inputs only now.
