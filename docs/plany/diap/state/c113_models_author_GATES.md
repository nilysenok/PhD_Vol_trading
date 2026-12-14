# C113. Снимки без рыночных данных

G1 CHECK API и временные маски. EXPECT точное совпадение обеих ролей.
G2 CHECK моменты и пороги. EXPECT целые и дроби без float.
G3 CHECK python3 -m pytest tests/diap/test_c113_models.py -q
EXPECT синтетика и отрицательные случаи, обе реализации.
G4 CHECK границы. EXPECT реального fit и рынка нет.
