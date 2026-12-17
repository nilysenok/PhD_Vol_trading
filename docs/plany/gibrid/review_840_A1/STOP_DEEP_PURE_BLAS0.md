# Independent checker implementation STOP

The first extended invented-data mixing check stopped under -W error inside
NumPy matrix_power -> _core_matmul: RuntimeWarning divide by zero encountered
in matmul. The finite positive stochastic matrix was artificial; no actual
data were opened. Primary diagnostic code and tolerances were unchanged.
The independent checker replaces only its matrix_power comparison with
explicit Python math.fsum row/column multiplication, keeping the same
h−1 terminal-law identity and original comparison bounds.
