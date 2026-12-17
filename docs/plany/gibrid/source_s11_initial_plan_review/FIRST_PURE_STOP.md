# First independent pure stop

The mock initially injected its body timeout only through Stream.read.
Python 3.9 HTTPResponse.read(amt) uses readinto, so the intended timeout
was not exercised and the fixture assertion stopped. Added the matching
readinto timeout injection. Primary transport, budgets, grammar, clock and
actual HTTP remain unchanged; all wire bytes were invented BytesIO data.
