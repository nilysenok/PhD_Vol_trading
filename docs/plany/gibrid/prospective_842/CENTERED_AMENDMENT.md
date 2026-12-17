# DYN842 numerical amendment CENTERED1 before quality

Original card, code and failed attempt remain immutable. The first D fit is
NOT passed. Training-only precision842_diagnostic.json demonstrates genuine
objective improvements smaller than the absolute scalar objective resolution.

Explicit technical amendment to the former no-second-solver restriction:
ONLY certified scipy2 precision failure permits ONE centered BFGS continuation.
All other failures STOP. Same J, tau1, free coordinates, starts, gtol1e-7 and
other options. Original plus continuation iterations must remain <=2000 for
D and FULL separately; first D has 1756 remaining after the original244.
Callback recentering changes numerical representation, not the objective.

First D resumes the preserved endpoint after exact past identity checks;
original first D is not rerun. Other prefixes retain original BFGS with the
same prospective precision trigger. Separate output early_842_fit_centered1;
first failure STOP, no overwrite, forecasts or quality permission.

Independent math/pure/static ACK: review_842_numerical/REVIEW.md. This is not
independent training. Every endpoint still needs the original forward-gradient
certificate and old tolerance. No local/global minimum or forecast gain claim.
Root owns one run after commit: run842_fit_centered --run --root-source-read.
