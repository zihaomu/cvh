import array
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import measure


class DeploymentTest(unittest.TestCase):
    def test_crop_requires_exact_bytes_and_size(self):
        with patch.dict(measure.APPS, crop=2):
            self.assertEqual(measure.compare("crop", b"ab", b"ab"), (0, 0))
            for data in (b"ac", b"a"):
                with self.assertRaises(ValueError):
                    measure.compare("crop", b"ab", data)

    def test_tensor_reports_rounding_but_rejects_invalid_values(self):
        def encode(a):
            return array.array("f", [a, 0.]).tobytes()

        with patch.dict(measure.APPS, preprocess=8):
            a = encode(1.)
            self.assertEqual(measure.compare("preprocess", a, encode(254/255)), (1, 1))
            for value in (253/255, 0.9999, float("nan")):
                with self.assertRaises(ValueError):
                    measure.compare("preprocess", a, encode(value))

    def test_bundle_counts_dependencies_once_and_fails_on_missing_files(self):
        with tempfile.TemporaryDirectory() as d:
            app = Path(d) / "crop"
            app.write_bytes(b"app")
            lib = Path(d) / "libopencv_core.so.414"
            with patch("measure.dependencies", return_value=({lib.name}, set())):
                with self.assertRaises(ValueError):
                    measure.inspect_payload(app, "shared")
                lib.write_bytes(b"shared")
                result = measure.inspect_payload(app, "shared")
                self.assertEqual((result["executable_bytes"], result["deployed_bytes"]), (3, 9))
                with self.assertRaises(ValueError):
                    measure.inspect_payload(app, "static")


if __name__ == "__main__":
    unittest.main()
