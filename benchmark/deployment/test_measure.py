import array
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import headers
import measure
import scale


class DeploymentTest(unittest.TestCase):
    def test_header_inventory_matches_entry_points(self):
        names = headers.inventory()
        self.assertIn("cvh/core/mat.h", names)
        self.assertIn("cvh/pipeline/operations.h", names)
        self.assertIn("cvh/recipes/model_input.h", names)
        self.assertTrue(all((headers.ROOT / "include" / n).is_file() for n in names))
        self.assertFalse(any("/detail/" in n for n in names))

    def test_trace_totals_exclude_nested_events(self):
        events = [{"name": "Total " + name, "dur": 12000} for name in
                  ("ExecuteCompiler", "Frontend", "Backend", "ParseClass", "ParseFunctionDefinition",
                   "InstantiateClass", "InstantiateFunction", "Optimizer", "CodeGenPasses")]
        events.append({"name": "Optimizer", "dur": 2000})
        self.assertEqual(headers.phases(events)["Optimizer_ms"], 12.)
        with self.assertRaises(KeyError):
            headers.phases(events[1:])

    def test_incremental_build_reuses_pch_and_other_objects(self):
        initial = {"consumer": 1, "entry.cpp.o": 1, "check_1.cpp.o": 1, "cmake_pch.hxx.pch": 1}
        after = {**initial, "consumer": 2, "entry.cpp.o": 2}
        scale.check_rebuild(initial, after, "entry.cpp")
        scale.check_rebuild(initial, initial, None)
        for invalid in (initial, {**after, "check_1.cpp.o": 2}, {**after, "cmake_pch.hxx.pch": 2}):
            with self.assertRaises(ValueError):
                scale.check_rebuild(initial, invalid, "entry.cpp")
        with self.assertRaises(ValueError):
            scale.check_rebuild(initial, after, None)

    def test_reject_stale_consumer_flags(self):
        values = dict(CMAKE_BUILD_TYPE="Release", CMAKE_CXX_COMPILER="/usr/bin/c++",
                      CMAKE_CXX_FLAGS="", CMAKE_CXX_FLAGS_RELEASE="-O3 -DNDEBUG",
                      CMAKE_EXE_LINKER_FLAGS="", CMAKE_EXE_LINKER_FLAGS_RELEASE="",
                      CMAKE_CXX_COMPILER_LAUNCHER=";".join(measure.TIMER),
                      CMAKE_GENERATOR="Unix Makefiles", CVH_ENABLE_OPTIMIZATION="ON")
        with tempfile.TemporaryDirectory() as d, patch("scale.read", return_value="compiler"):
            root = Path(d)
            def check(**changes):
                (root / "CMakeCache.txt").write_text("".join(
                    f"{k}:STRING={v}\n" for k, v in dict(values, **changes).items()))
                return scale.toolchain(root, "cvh")
            self.assertEqual(check()["version"], "compiler")
            for changes in (dict(CMAKE_CXX_FLAGS_RELEASE="-O0"), dict(CVH_ENABLE_OPTIMIZATION="OFF"),
                            dict(CMAKE_EXE_LINKER_FLAGS="-flto")):
                with self.assertRaises(ValueError):
                    check(**changes)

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

    def test_reject_package_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "reference.txt").write_text("4.14.0\n")
            with self.assertRaises(ValueError):
                measure.reference(root, root)

    def test_compiler_count_and_peak(self):
        proc = measure.subprocess.CompletedProcess([], 0, b"", b"  42 maximum resident set size\n"
                                                          b"  19 maximum resident set size\n")
        with patch("measure.subprocess.run", return_value=proc):
            unit = 1 if measure.sys.platform == "darwin" else 1024
            self.assertEqual(measure.measure([], 2)[1], 42 * unit)
            with self.assertRaises(ValueError):
                measure.measure([], 1)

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
