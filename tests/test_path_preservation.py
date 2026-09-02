import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from path_preservation import preserve_file_entry


class PreserveFileEntryTests(unittest.TestCase):
    def _start_preserving_process(self, original, generated):
        child_code = "\n".join([
            "import time",
            "from pathlib import Path",
            "from path_preservation import preserve_file_entry",
            f"original = Path({str(original)!r})",
            f"generated = Path({str(generated)!r})",
            "with preserve_file_entry(original):",
            "    original.symlink_to(generated)",
            "    print('ready', flush=True)",
            "    time.sleep(60)",
        ])
        process = subprocess.Popen(
            [sys.executable, "-c", child_code],
            cwd=Path(__file__).resolve().parents[1],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        ready = process.stdout.readline().strip()
        if ready != "ready":
            if process.poll() is None:
                process.kill()
            _, stderr = process.communicate(timeout=5)
            self.fail(f"preserving child did not start: {stderr}")
        return process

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

    def test_next_run_recovers_original_after_process_is_killed(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            work_dir = Path(temp_dir)
            original = work_dir / "test.jsonl"
            generated_one = work_dir / "generated-one.jsonl"
            generated_two = work_dir / "generated-two.jsonl"
            original.write_text("original dataset", encoding="utf-8")
            generated_one.write_text("generated one", encoding="utf-8")
            generated_two.write_text("generated two", encoding="utf-8")

            process = self._start_preserving_process(original, generated_one)
            process.kill()
            process.communicate(timeout=5)

            self.assertTrue(original.is_symlink())
            with preserve_file_entry(original):
                original.symlink_to(generated_two)
                self.assertEqual(original.read_text(encoding="utf-8"),
                                 "generated two")

            self.assertFalse(original.is_symlink())
            self.assertEqual(original.read_text(encoding="utf-8"),
                             "original dataset")

    @unittest.skipUnless(os.name == "posix", "POSIX signal semantics required")
    def test_sigterm_restores_original_before_process_exits(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            work_dir = Path(temp_dir)
            original = work_dir / "test.jsonl"
            generated = work_dir / "generated.jsonl"
            original.write_text("original dataset", encoding="utf-8")
            generated.write_text("generated dataset", encoding="utf-8")

            process = self._start_preserving_process(original, generated)
            process.terminate()
            process.communicate(timeout=5)

            self.assertFalse(original.is_symlink())
            self.assertEqual(original.read_text(encoding="utf-8"),
                             "original dataset")

    def test_rejects_second_process_for_the_same_path(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            work_dir = Path(temp_dir)
            original = work_dir / "test.jsonl"
            generated = work_dir / "generated.jsonl"
            original.write_text("original dataset", encoding="utf-8")
            generated.write_text("generated dataset", encoding="utf-8")

            process = self._start_preserving_process(original, generated)
            try:
                with self.assertRaisesRegex(RuntimeError,
                                            "already being preserved"):
                    with preserve_file_entry(original):
                        pass
            finally:
                process.kill()
                process.communicate(timeout=5)


if __name__ == "__main__":
    unittest.main()
