# S5/1734 fresh routing architecture review

G1: R_ONLY authority/identity/selected reader boundary reviewed.
CHECK: source-only comparison of ROUTING sections1–4 with frozen D/DV/IX.
EXPECT: no V authority or CELlink in R; real native identities, no globalpatch.
EVIDENCE: source-only PASS. Полностью прочитаны исходныйROUTING390 и финальный456строк+authorstate. Точечно сопоставлены frozenD/DV/IX: R_ONLY не содержитVполей/веток/пропусков/CELlink, nativeVguard не симулируется. File-levelresolvedidentity обязателен отдельно от native_nastoyashchie=True. FDadapter сохраняет date/режим guard передopen и native_chasy/sobrat/денежнуюсемантику; mandatorydiv/index/rate иselected-onlyprovenance заданы. Фактическихreader/identityfixtures в этомproseleafнебыло, онипредусловиеследующегокода.

G2: Single-pass collector/cache/callback/recovery contracts reviewed.
CHECK: source-only comparison sections5–9 with native E/CP/U/VO.
EXPECT: observational collector equivalence,22+22calls, isolatedcache,21committedlocks beforeV.
EVIDENCE: source-only PASS по nativeE.poschitat/E._odin/CP.schitat/U/VO. Single-passcollector одинE._odin наchild, tuple неизменён, sameCP/plecho/book/schema/sort/service. Executedtransitions отделены отrawsignals; pureSRfeaturetrace без финансовогоrerun. Healthy22author+22own/440childpaths каждойроли; baselineequivalence доединственногоterminal. Numba env/phasepolicy exact; cold/Rfresh, syntheticwarmтолькоhashedcoldsyntheticoutput. FutureV21commit доcontexts, новыйcallbackбезno-verify, nativeguard/SHA/ROOT неизменны, recoveryfailclosed безdeletion/retry. Никакихфактическихоперацийсмаршрутами/git/cache не было.

G3: Concrete amendments resolved and final scope verdict saved.
CHECK: manual reread of final ROUTING and s5_1734_routing_review.md.
EXPECT: GO or exact obligatory changes for R_ONLY codeleaf separately from V.
EVIDENCE: все4группызамечаний author/root получили до кода ивнесли: baselineoneoutcome, FDpinnedTOCTOU сявнымthreatmodel, executed-vs-rawevents, inheritedNUMBAallowlist+warmexception. ФинальныйROUTINGSHA256da341e16d9ec69f7a8374db57460e1913653a3577bc9068423d442c7f1e3bbf2 (456строк). Review GO только отдельномуR_ONLYcodeleaf; не R-execution/V. ИзмененияI/O требуют synthetic equivalence, полныйchecker/parentCHECK до R22. Закрыто3из3.

EVIDENCE UPDATE: последняяobservabilityформализация прочитана отдельно: raw_potential_sob=null/raw_sob_status=unavailable_public_API, pureSRfeaturetrace отдельныйnamespace и неsubstituteполногоSob. Финальный463строкиSHA2566e615575b5d684a509f695537b6ef750c45049f821f7c382396afa3b6974a44d; GOсохранён строгоR_ONLYcodeleaf, не R/Vexecution.
