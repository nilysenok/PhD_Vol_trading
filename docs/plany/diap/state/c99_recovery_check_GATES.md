# C99 recovery check

G1 CHECK: SHA256 of recovered sources versus exact Write payload manifest.
EXPECT: all bytes match; adaptations limited to documented paths.
EVIDENCE:19 extracted files SHA256 match manifest; all7 replay *.py differ from extracted originals only by replacing absolute scratchpad prefix with recovery/replay. No transcript content outside extracted payloads read.

G2 CHECK: recovery reproduction command, compare controls and tier2 to retained development report.
EXPECT: agreement within rounding tolerance, otherwise explicit differences.
EVIDENCE:s1/s2 logs match retained c99_setka_S6.md to shown precision: control2.673,С1.898,В1.880,СВ1.412; Я2 2.396/1.547/1.436/.917; no-season1.435/1.040. Source signal engine shared: verification of recovery, not independent engine certification.

G3 CHECK: csv.DictReader structural check and accounting classification.
EXPECT:23 entries, aggregate27 distinct configurations retained, no invented precision.
EVIDENCE: executed recovered c111s6_csv.py;23 rows8fields; classifications8procedures7attemptRows6recounts1table1historicalError; aggregate27 preserved in exactly one description. No lost-call claim made from row count alone. Original CSV bytes not recoverable; values reproduced from recovered code, not rounded report.
