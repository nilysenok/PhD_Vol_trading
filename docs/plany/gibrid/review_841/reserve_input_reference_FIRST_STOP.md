# First pure helper-test stop

The schema fixture initially indexed calendar/cut positional arguments as
coordinates/calendar and stopped with IndexError in its query-shape check.
All prior geometry comparisons had passed. Corrected fixture argument
positions 8/9; helper/model thresholds and actual input scope unchanged.

Architecture subsequently identified an empty query interaction shape: the
list-built (0,) interaction must be reshaped to (0,12) so the final level
block remains (0,15). Corrected before actual reads and added empty fixture.
Nonempty mathematics, primary model and thresholds are unchanged.
