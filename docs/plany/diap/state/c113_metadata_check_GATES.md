# C113 independent metadata — synthetic only

G1 CHECK API/projected schemas/bounds before code.
EXPECT 3tables/exact17/naiveMSK and supportoutput; noOHLC/labelread.
EVIDENCE API confirmed to root;support67PASS;C113_METADATA.md read.
G2 CHECK exact nativeSTANDARD/commondate coverage/_defined thresholds.
EXPECT uniqueorderedkeys,strictbools,previousstandarddates21/20.
EVIDENCE PASS60tests14.40s,warnings0;nativekeys exactly rawSTANDARD,commonkeysrawdates;_defined equals unique previousstandarddate count>=21/20 inclweekendonly/nativeempty;typedflags/currentdefinedfiniteguards.
G3 CHECK generated BOTH projections vsfullsupport Jan2015/July2015.
EXPECT exact selected/counts/reasons/status,strictendpoint/slots.
EVIDENCE PASSgenuine projected own+author110 contexts vsfullsupport bothroles forS5/S6,Jan2015/July2015;positiveclosed/warmup/missing/zero/div/open/purged;1000VALID/999COLD;supportoutput5ISOstrings/physicalordering exact.
G4 CHECK negativeprojected corruptions and no financial/source calls.
EXPECT middledeletion/foreign/clock/bool/definedbad=>ERROR;
no extra columns/read orsource/teacher/fit calls.
EVIDENCE PASS40parameterized corruption cases +commonflagcases rejectmiddledeletion/time/coverage/foreign/extraOHLC/bool/numeric/definedmaskerrors;monkeypatchprepare/sourcefinancialcalls forbidden;syntheticframesonly.
G5 CHECK fourpasses/finalCHECK/freeze/verdict.
EXPECT syntheticonly/source<=500/functions<=60;ROOTrepeatnext.
EVIDENCE PASSfourpasses completeAPI/schema;expertpriorstandardcount/endpoint;negativecoverage/mutations;cleanAST+sourcefreeze. Own90lines/max22function,test143/max23. ROOTrepeatandhistoricalauthorization pending.

Final CHECK: python3 -m pytest tests/diap/test_c113_metadata.py -q
60 PASS14.40s,warnings0. No historicalarchive/read/count or P&L/teacher/
fit; support N in tests only generated. EmptySTANDARD is valid iff raw
has noSTANDARDrows; common still covers every observed rawdate.
OwnSHA072e8bfc4b0f8ee664661146e29a9ede6d30d5593cf864af7458ba3b20306da0.
TestSHA7468c57e20ec1a7691a4fa2915963c674b64ee81fe648dd05d5518031e7e3c72.
