"""List schemas and counts from a verified, local generated C131 fixture."""
import io
import json
from pathlib import Path
import sys

import pyarrow.parquet as pq

from check import checked_read, require, sha
from stress import entries, read_proof
from wave import HERE


def audit(proof, output):
    root, roles = read_proof(proof)
    schemas = {}
    manifest = {}
    for role in roles:
        item = {}
        for path, location, expected in entries(root, role):
            raw, _ = checked_read(location)
            require(sha(raw) == expected["sha256"], "fixture changed")
            if path.suffix != ".parquet":
                continue
            parquet = pq.ParquetFile(io.BytesIO(raw))
            schema = parquet.schema_arrow
            key = sha(schema.serialize().to_pybytes())
            schemas.setdefault(key, [(field.name, str(field.type), field.nullable) for field in schema])
            item[str(path)] = dict(schema=key, rows=parquet.metadata.num_rows,
                                   row_groups=parquet.num_row_groups, sha256=expected["sha256"])
        require(len(item) == 232, "unexpected Parquet table count")
        manifest[role["role"]] = item
    with output.open("x") as stream:
        json.dump(dict(proof=sha(proof.read_bytes()), schemas=schemas, tables=manifest),
                  stream, sort_keys=True, separators=(",", ":"))
        stream.write("\n")


if __name__ == "__main__":
    require(len(sys.argv) == 3, "usage: schema_inventory.py exact-proof.jsonl inventory.json")
    proof, output = (Path(arg).resolve() for arg in sys.argv[1:])
    require(proof.parent == output.parent == HERE and proof.suffix == ".jsonl"
            and output.suffix == ".json", "local proof only")
    audit(proof, output)
