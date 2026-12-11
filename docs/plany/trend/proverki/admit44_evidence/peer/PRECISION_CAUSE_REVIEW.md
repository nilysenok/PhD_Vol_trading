# First-failure44 exact cause review, before comparator repair

No peer numericaljob/rawmodel/U6/retry. Read run1 traceback andarchitect's
saved-only investigation log/result. Mathematical/source traceback independently
read in R9.add_kal9 and KAL.kal_values. Rootcause nowconfirmed, not inferredfrom
maxerroralone.

Failure2558 G44B gbr2q50+dv, registry.ret_k:
rawindependentret25217.667058823529413, storedret17.66705882;
factor1.000233426704015; old owncalendar17.67118279 vs CSV17.67118278.
Failure2560 G44B gbr4q50+dv:
rawret25219.243529411764705, storedret19.24352941;
samefactor; old owncalendar19.24802137 vs CSV19.24802136.
Actualmaxbinarydifference1.000000082740371e-08, stoppingatglobal1e-8.
Sidecar17significantdigit strings representtheCSVcalendarfloat (respectively
17.671182779999999 and19.248021359999999), not an independentfinancialdifference.

Productioncontract documentedandimplemented:
R9.add_kal9 serializesbaseR6row%.10g then readsroundtrip;
KAL.kal_values multiplies thatserializedret and finalr10. Correctprojection
therefore r10(r10(ret252)*factor). Ownmetrics currentlyr10(ret252*factor),
omitting intermediateprojection. Saved-only investigation exactprojection
equals storedcalendarvalues. This is checkerexpectedrepresentation defect,
notrawprices/signal/cash/RF/annualizationfactor or needforlargertolerance.

Peer endorses onlyminimalexpectedlegacyprojectionrepair, keeping independently
computedrawret252 andallfinancialdata/formulas intact. Nochange production/
registry/sidecar. Do not globalinflateatol or bypasswronglastdigit. Beforeone
retry require smallREDoldprojection andGREENnewprojection atbothknownpoints,
plus negativewrongstoredvalue case(s), invariantglobalthreshold and frozen
scientificsource/data. Peer will reviewactualdiff beforeparentretryGO.
