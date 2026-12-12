# C109 parent generated CHECK
G1 CHECK compare 12 frozen SHA and check for duplicate runs. EXPECT exact and idle. EVIDENCE 12/12 MATCH 343444875f4509f08097648d9d7b0d641fa43f47bb2203584115c5385abc33e8, no active producer or prior full postcheck directory.
G2 CHECK python3 docs/plany/diap/krugi/postcheck_c109_parameter_proof.py --out /tmp/diap_c109_postcheck_parent_full_20261212
EXPECT exit0, 143 PASS, all markers, stable evidence. EVIDENCE v1 and v2 each 142 PASS, 1 FAIL. Final v3 exit0, 147 PASS 1579.99s, stable, all markers present.
G3 CHECK inspect proof, log SHA, rich logical report and source maps. EXPECT 14 views, 238 arrays, only S5-3/S6-3 original author type failures, zero forbidden calls. EVIDENCE v3 PASS. Checked 102 witnesses, 14 views, 238 arrays, only both expected strict failures and zero forbidden calls.
G4 CHECK verify committed source and durable evidence hashes. EXPECT matching proof. EVIDENCE git cat-file --batch SHA256 against e5765b6ed PASS 168/168. Six v3 gzip roundtrips identical.

G2 amendment before v3. v1 failed on the pytest current symlink and v2 on asymmetric paper_days schemas. Keep both failed runs. v3 adds four regression cases. EXPECT 147 PASS including all prior 143. Use identical command with _v3 appended to the original output directory.
G3 amendment. Check all AUTHOR daily columns including vhody, oborot and komissiya against independent saved ledger by sample and date. Unfinished paper entries have no daily labels and remain in full ledger checks. Targeted 4 passed, 80 deselected. Saved synthetic v2 direct comparison 14 views PASS, maximum 2.842170943040401e-14.

Closed 4/4. Full details in krugi/postcheck_c109_parameter_parent.md. Synthetic qualification only.
