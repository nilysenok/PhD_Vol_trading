# Native pure adapter type STOP

First invented raw-prefix test stopped at pandas pivot[names], because the
registered fixed tuple was interpreted as one multi-index column key by
the legacy raw-feature primitive. The thin wrapper now passes list(names),
preserving order/values and the old primitive's normal calling convention.
No actual source or841 inputs/labels read; no primary code or HP changed.
