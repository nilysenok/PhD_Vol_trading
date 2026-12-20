"""Small deterministic failure injections for the preflight writer."""
import errno
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from check import BLOCK, GIB, META, Role, VOLUME, check_capacity


class Guards(unittest.TestCase):
    def test_complete_payload_must_fit_on_volume(self):
        full = 2 * BLOCK
        with self.assertRaisesRegex(RuntimeError, "volume reserve"):
            check_capacity(0, BLOCK, 2 * GIB + META + full - 1, GIB, full)

    def test_clone_failure_does_not_fall_back(self):
        with tempfile.TemporaryDirectory(prefix="c131-guard-", dir=VOLUME) as directory:
            role = Role(Path(directory) / "author", GIB, lambda *args, **kwargs: None)
            first = b"A" * (BLOCK + 2)
            role.publish("first.bin", first, (), 0)
            for reason in (errno.ENOTSUP, errno.ENOSPC):
                with self.subTest(reason=reason):
                    with patch("check.clone", side_effect=OSError(reason, "injected")) as clone:
                        with self.assertRaises(OSError) as caught:
                            role.publish("second.bin", first + b"B", (), 0)
                        self.assertEqual(caught.exception.errno, reason)
                        clone.assert_called_once()
                    self.assertFalse((role.path / "second.bin").exists())
                    self.assertEqual((role.path / "first.bin").read_bytes(), first)


if __name__ == "__main__":
    unittest.main()
