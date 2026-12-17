# First pure helper-test stop

The schema fixture initially indexed calendar/cut positional arguments as
coordinates/calendar and stopped with IndexError in its query-shape check.
All prior geometry comparisons had passed. Corrected fixture argument
positions 8/9; helper/model thresholds and actual input scope unchanged.
