"""Offline regression checks for the worked LARRY example."""

import importlib.util
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("larry_run", HERE / "run.py")
example = importlib.util.module_from_spec(spec)
spec.loader.exec_module(example)


class ExampleTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.inputs = self.folder / "input"
        shutil.copytree(HERE / "input", self.inputs)

    def test_reference(self):
        out = self.folder / "out"
        example.run(self.inputs, out)
        example.check(out)
        self.assertTrue((out / "calibration.png").stat().st_size > 1000)

    def test_disjoint_families(self):
        f = self.inputs / "split.csv"
        head, *roles = example.read(f)
        roles[-1][0] = roles[0][0]
        example.save(f, head, roles)
        with self.assertRaisesRegex(ValueError, "family identifier"):
            example.load(self.inputs)

    def test_label_alignment(self):
        f = self.inputs / "b.csv"
        head, *rows = example.read(f)
        head[1], head[2] = head[2], head[1]
        example.save(f, head, rows)
        with self.assertRaisesRegex(ValueError, "class names"):
            example.load(self.inputs)

    def test_unseen_test_labels(self):
        # Replace the class assignment in test well B while preserving each depth.
        before, _, _, old_means = example.predict(self.inputs, package_only=True)
        f = self.inputs / "b.csv"
        head, *rows = example.read(f)
        roles = example.read(self.inputs / "split.csv")[1:]
        for row, role in zip(rows, roles):
            if role[1] == "test":
                row[1:] = row[2:] + row[1:2]
        example.save(f, head, rows)
        after, _, _, new_means = example.predict(self.inputs, package_only=True)
        self.assertEqual(old_means[1], new_means[1])
        np.testing.assert_array_equal([r[7] for r in before], [r[7] for r in after])
        self.assertNotEqual([r[5] for r in before], [r[5] for r in after])
        self.assertNotEqual([r[9] for r in before], [r[9] for r in after])


if __name__ == "__main__":
    unittest.main()
