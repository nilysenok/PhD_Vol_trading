# Pure fixture setup STOP

Independent actual_pure.py first run raised NameError n at construction of
the invented Sessions dictionary: omitted outer `for n in names`. Fixed
that fixture comprehension only. No primary/runtime/HP/code-under-validation
changed; no actual source/forecast/Y read, no quality/final. First error
was at actual_pure.py line28 before router replay.
