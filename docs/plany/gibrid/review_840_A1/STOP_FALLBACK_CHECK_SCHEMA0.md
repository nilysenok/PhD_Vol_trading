# Independent fallback CHECK schema STOP

17.12.2026, synthetic only. Initial creation passed all assertions. First
--check failed when comparing Python tuple rank_cases with JSON list.
No primary, historical or model failure; no A1 RV/process/head/loss read.
Fixed the checker output to list(expected), matching the existing JSON.
Existing fallback_validation.json was not changed. No numerical threshold,
fixture, policy or primary artifact changed. Retained error: AssertionError
at fallback_check.py main JSON equality.
