# Pure fixture source-order STOP

Second invented fixture run reached the independent row/session hash check
and failed because fixture PURE_0,PURE_1,PURE_2,... was not lexically sorted
like the primary's source ticker/date order. Registered real17 names are
lexically ordered; changed fixture names only to zero-padded PURE_00 etc.
No actual data/primary/runtime/HP or checker equation changed. First STOP0
remains. This failure preceded any historical validation.
