# Приёмка826

- CHECK: карточка K829 и review_826/CRITIQUE.md до счёта.
  EXPECT: только учебная диагностика. EVIDENCE: названные документы.
- CHECK: python3 docs/plany/gibrid/review_826/check.py
  EXPECT:816 epochs,1428 comparisons, все совпали до1e-10.
  EVIDENCE: ../review_826/validation.json, ../review_826/REVIEW.md.
- CHECK: синтетические stable/reversed, constant x и rho scaling.
  EXPECT: правильный знак, нулевой градиент, инвариантность.
  EVIDENCE: ../review_826/check.py, ../review_826/validation.json.
- CHECK: ANALIZ.md против исходного поручения.
  EXPECT: цель открыта; прогнозные коэффициенты не выбраны.
  EVIDENCE: ANALIZ.md.
