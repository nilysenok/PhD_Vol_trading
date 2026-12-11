# Root integration — saved counts

G1 independent fake CHECK: PASS.
CHECK: python3 -m pytest tests/diap/test_luchshij_saved_counts.py -q
EVIDENCE: ROOT 45 passed in0.23s, exit0; no markets/history.
G2 source SHA: PASS 0d028d895c38c191653129d09296932928f55715b055473d8e72849b55be7d4f.
G3 committed source before apply: PASS d5c2ec17f.
G4 actual plan/verify/apply/check: PASS exit0;3edits,35053unchangedbytes,history_calls0.
OUT: data/run/diap_luchshij_saved_counts_01.
Packet SHA aa803cb415732e306da6a247db48f29c67cb5b472bb9d1ca4f2fe47088cbcb35.
Source SHA df5698b0a609f42a545dac2de67debd534069b6ad2b491e94f7a1a0e7f8c41a1.
GO applies only after G3, token LUCHSHIJ_SAVED_COUNTS_ROOT_GO.
No old generator, strategy, R/V, fit or market reads authorized.
