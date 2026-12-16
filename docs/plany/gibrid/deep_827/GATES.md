# Приёмка827

- CHECK: K830 и предварительная критика проверяющего.
  EXPECT: только фиксированный луч, новые прогнозы отсутствуют.
  EVIDENCE: K830_krug827.md, ../review_827/REVIEW.md.
- CHECK: python3 docs/plany/gibrid/review_827/check.py
  EXPECT: независимый brentq/logsumexp,6 совпавших минимумов до1e-9.
  EVIDENCE: ../review_827/validation.json.
- CHECK: diagnostic827.run восстановление beta/L1.
  EXPECT: совпадение исходным824 до1e-10.
  EVIDENCE: ray.csv, diagnostic827.py.
- CHECK: ANALIZ.md.
  EXPECT: учебное улучшение отделено от качества прогнозов.
  EVIDENCE: ANALIZ.md.
