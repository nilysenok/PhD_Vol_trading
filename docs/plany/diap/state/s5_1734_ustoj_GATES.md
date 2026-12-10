# S5 1734 diagnostic preparation gates

G1 Description and code support, no R/V strategy calculation
CHECK: parse only registry1734 description; pure U.sosedi(op)
EXPECT: base hash,20rules,exact neighbour list and execution gaps
EVIDENCE: hash d25323b9e92b479c;15native+6canonical additions;
oldsha808f99d7 vs currentc14f82cb; no vyhod_rost shifts in native generator

G2 Reproducible leaf with safety boundaries
CHECK: manual comparison of leaf to source and schemas; gate semantics
cannot be completely proven by a text search while implementation is absent
EXPECT: fixed21, R-only proof, independent review, signed permit,
lock commit before V, explicit outputs/check/show commands
EVIDENCE: leaf written; no permit/lock/data/registry writes, no V read

G3 Independent review of this preparation
CHECK: separate checker source/description review (not V)
EXPECT: confirms exact hashes and identifies any missing precondition
EVIDENCE: pending

Implementation and R-proof remain required as the next leaf;
no diagnostic V opening is authorised by this preparation alone.
