import os
import tempfile
import unittest
from pathlib import Path

from path_preservation import preserve_file_entry


class PreserveFileEntryTests(unittest.TestCase):
    def test_restores_original_regular_file_after_temporary_symlink(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            work_dir = Path(temp_dir)
            original = work_dir / "test.jsonl"
            generated = work_dir / "generated.jsonl"
            original.write_text("original dataset", encoding="utf-8")
            generated.write_text("generated dataset", encoding="utf-8")

            with preserve_file_entry(original):
                original.symlink_to(generated)
                self.assertEqual(original.read_text(encoding="utf-8"),
                                 "generated dataset")

            self.assertFalse(original.is_symlink())
            self.assertEqual(original.read_text(encoding="utf-8"),
                             "original dataset")

    def test_restores_original_symlink_with_the_same_link_target(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            work_dir = Path(temp_dir)
            original = work_dir / "test.jsonl"
            old_target = work_dir / "old.jsonl"
            new_target = work_dir / "new.jsonl"
            old_target.write_text("old dataset", encoding="utf-8")
            new_target.write_text("new dataset", encoding="utf-8")
            original.symlink_to("old.jsonl")

            with preserve_file_entry(original):
                original.symlink_to(new_target)

            self.assertTrue(original.is_symlink())
            self.assertEqual(os.readlink(original), "old.jsonl")
            self.assertEqual(original.read_text(encoding="utf-8"),
                             "old dataset")

    def test_removes_temporary_symlink_when_original_path_was_absent(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            work_dir = Path(temp_dir)
            original = work_dir / "test.jsonl"
            generated = work_dir / "generated.jsonl"
            generated.write_text("generated dataset", encoding="utf-8")

            with preserve_file_entry(original):
                original.symlink_to(generated)

            self.assertFalse(os.path.lexists(original))

    def test_restores_original_file_when_the_test_run_raises(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            work_dir = Path(temp_dir)
            original = work_dir / "test.jsonl"
            generated = work_dir / "generated.jsonl"
            original.write_text("original dataset", encoding="utf-8")
            generated.write_text("generated dataset", encoding="utf-8")

            with self.assertRaisesRegex(RuntimeError, "test run failed"):
                with preserve_file_entry(original):
                    original.symlink_to(generated)
                    raise RuntimeError("test run failed")

            self.assertFalse(original.is_symlink())
            self.assertEqual(original.read_text(encoding="utf-8"),
                             "original dataset")


if __name__ == "__main__":
    unittest.main()
