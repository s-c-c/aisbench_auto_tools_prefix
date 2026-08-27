import contextlib
import importlib
import io
import sys
import types
import unittest
from unittest import mock


def _import_cli_without_runtime_dependencies():
    generated_dataset = types.ModuleType("generate_dataset")
    generated_dataset.__all__ = []

    save_file = types.ModuleType("save_file")
    save_file.get_data = None
    save_file.save_csv = None
    save_file.save_log = None

    prefix_metrics = types.ModuleType("cal_prefix_hit_rate")
    prefix_metrics.__all__ = []

    with mock.patch.dict(
        sys.modules,
        {
            "generate_dataset": generated_dataset,
            "save_file": save_file,
            "cal_prefix_hit_rate": prefix_metrics,
        },
    ):
        return importlib.import_module("aisbench_test")


aisbench_test = _import_cli_without_runtime_dependencies()


class SpecDecodePassthroughTests(unittest.TestCase):
    def test_cli_help_exposes_spec_decode_switch(self):
        stdout = io.StringIO()
        with (
            mock.patch.object(sys, "argv", ["aisbench_test.py", "--help"]),
            contextlib.redirect_stdout(stdout),
            self.assertRaises(SystemExit) as exit_context,
        ):
            aisbench_test.parse_arguments()

        self.assertEqual(exit_context.exception.code, 0)
        self.assertIn("--spec-decode", stdout.getvalue())

    def test_enabled_switch_is_forwarded_to_aisbench_commands(self):
        with mock.patch.object(
            sys, "argv", ["aisbench_test.py", "--spec-decode"]
        ):
            args = aisbench_test.parse_arguments()

        aisbench_test.spec_decode = args.spec_decode
        for test_accuracy in (False, True):
            with self.subTest(test_accuracy=test_accuracy):
                aisbench_test.test_accuracy = test_accuracy
                command = aisbench_test.generate_aisbench_command("default_perf")

                self.assertEqual(command.split().count("--spec-decode"), 1)
                if not test_accuracy:
                    self.assertLess(
                        command.index("--spec-decode"), command.index("2>&1")
                    )

    def test_spec_decode_is_not_forwarded_by_default(self):
        with mock.patch.object(sys, "argv", ["aisbench_test.py"]):
            args = aisbench_test.parse_arguments()

        aisbench_test.spec_decode = args.spec_decode
        for test_accuracy in (False, True):
            with self.subTest(test_accuracy=test_accuracy):
                aisbench_test.test_accuracy = test_accuracy
                command = aisbench_test.generate_aisbench_command("default_perf")

                self.assertNotIn("--spec-decode", command)


if __name__ == "__main__":
    unittest.main()
