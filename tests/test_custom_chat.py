import contextlib
import io
import runpy
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from itertools import product
from pathlib import Path
from unittest import mock


# CLI tests do not need PyTorch, pandas or the third-party AISBench installation.
with mock.patch.dict(sys.modules, {
    "generate_dataset": types.ModuleType("generate_dataset"),
    "save_file": mock.Mock(),
    "cal_prefix_hit_rate": types.ModuleType("cal_prefix_hit_rate"),
}):
    import aisbench_test as cli


class CustomChatTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.data = self.root / "user's chat {raw}.jsonl"
        self.raw = ('{"prompt":[{"role":"system","content":"原文"},'
                    '{"role":"user","content":"{user}"}],"answer":"ok"}\n' * 2).encode()
        self.data.write_bytes(self.raw)

    def parse(self, *flags):
        with mock.patch.object(sys, "argv", ["aisbench_test.py", *flags]):
            return cli.parse_arguments()

    def chat(self, *flags):
        return self.parse("--dataset_type", "custom_chat", "--dataset", str(self.data), *flags)

    def test_original_modes(self):
        for mode in ("normal", "prefix_cache"):
            args = self.parse("--dataset_type", mode)
            self.assertEqual(args.input_len, 3500)
            self.assertIs(args.ignore_eos, True)
            self.assertEqual((args.data_num, args.output_len, args.concurrency), (8192, "1500", "2048"))
        self.assertTrue(self.parse("--test_accuracy").test_accuracy)
        self.assertIs(self.parse("--dataset", "GSM8K.jsonl").ignore_eos, True)
        self.assertIs(self.parse("--test_accuracy").ignore_eos, True)

    def test_ignore_eos_syntax(self):
        self.assertIs(self.chat("--ignore_eos").ignore_eos, True)
        self.assertIs(self.parse("--ignore-eos=False").ignore_eos, False)
        self.assertIs(self.chat("--ignore_eos", "1").ignore_eos, True)
        self.assertIs(self.parse("--ignore_eos", "0").ignore_eos, False)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.parse("--ignore_eos", "invalid")

    def test_chat_independent_lengths_and_thinking(self):
        for fixed, ignore_eos, thinking in product((False, True), repeat=3):
            with self.subTest(fixed=fixed, ignore_eos=ignore_eos, thinking=thinking):
                flags = ["--input_len", "4096"] if fixed else []
                if thinking:
                    flags.append("--enable_think")
                args = self.chat(*flags, "--output_len", "2048", "--ignore_eos", str(ignore_eos).lower())
                _, source = self.run_client(args)[0]
                self.assertEqual("FixedLengthChatTemplate" in source, fixed)
                self.assertIn(f"'ignore_eos': {ignore_eos}", source)
                self.assertIn(f"'enable_thinking': {thinking}", source)
                self.assertIn("'max_out_len': 2048", source)

    def test_gsm8k_independent_lengths_and_thinking(self):
        shutil.copyfile(Path(cli.__file__).with_name("default_api.py"), self.root / "default_api.py")
        models = types.ModuleType("ais_bench.benchmark.models")
        models.VLLMCustomAPIChatStream = object
        for accuracy in (False, True):
            for fixed, ignore_eos, thinking in product((False, True), repeat=3):
                flags = ["--input_len", "4096"] if fixed else ["--dataset", "GSM8K.jsonl"]
                flags.extend(["--ignore_eos", str(ignore_eos).lower()])
                if accuracy:
                    flags.append("--test_accuracy")
                if thinking:
                    flags.append("--enable_think")
                args = self.parse(*flags)
                with (
                    self.subTest(accuracy=accuracy, fixed=fixed, ignore_eos=ignore_eos, thinking=thinking),
                    mock.patch.dict(vars(cli), api_test_type="VLLMCustomAPIChatStream",
                                    api_test_abbr="test", enable_think=args.enable_think,
                                    test_accuracy=args.test_accuracy, MODEL_PATH="model",
                                    MODEL_NAME="test", API_KEY="", HOST_IP="127.0.0.1",
                                    HOST_PORT="3344", WORK_PATH=str(self.root)),
                    mock.patch.object(cli, "symlink_force"),
                    mock.patch.dict(sys.modules, {models.__name__: models}),
                    contextlib.chdir(self.root),
                    contextlib.redirect_stdout(io.StringIO()),
                ):
                    cli.modify_aisbench_api("10", "2048", request_rate_param="0", ignore_eos=args.ignore_eos)
                    kwargs = runpy.run_path("temp_api.py")["models"][0]["generation_kwargs"]
                    self.assertEqual(kwargs, dict(temperature=0, ignore_eos=ignore_eos,
                                                 chat_template_kwargs=dict(enable_thinking=thinking)))
                    self.assertIs(kwargs["chat_template_kwargs"]["enable_thinking"], thinking)
                    self.assertIs(kwargs["ignore_eos"], ignore_eos)

    def test_python_template_is_rendered_without_overwriting_it(self):
        template = Path(cli.__file__).with_name("custom_chat_perf.py")
        original = template.read_bytes()
        compile(original, str(template), "exec")
        self.data = self.data.rename(self.root / "user's model_config_for_replace.jsonl")
        command, source = self.run_client(self.chat())[0]
        self.assertNotEqual(Path(command[1]).resolve(), template.resolve())
        self.assertEqual(template.read_bytes(), original)
        self.assertIn("path=" + repr(str(self.data.resolve())), source)
        self.assertNotIn("**model_config_for_replace", source)

    def test_invalid_inputs(self):
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                self.parse("--dataset_type", "custom_chat")
            for flags in [("--test_accuracy",), ("--prefix_test",), ("--data_num", "3"),
                          ("--data_num", "0"), ("--concurrency", "0"), ("--output_len", "-1"),
                          ("--input_len", "0")]:
                with self.subTest(flags=flags), self.assertRaises(SystemExit):
                    self.chat(*flags)
            for invalid in (b"", b"{", b'{"question":"wrong field"}', b'{"prompt":[]}'):
                self.data.write_bytes(invalid)
                with self.assertRaises(SystemExit):
                    self.chat()

    def run_client(self, args, status=0):
        calls = []

        def start(command, **kwargs):
            self.assertFalse(kwargs.get("shell"))
            config = Path(command[1])
            source = config.read_text(encoding="utf-8")
            compile(source, str(config), "exec")
            calls.append((command, source))
            process = mock.MagicMock()
            process.__enter__.return_value.stdout = ["metric line\n"]
            process.__enter__.return_value.returncode = status
            return process

        with mock.patch.object(cli, "open", mock.mock_open()), \
                mock.patch.object(cli, "save_result") as save, \
                mock.patch.object(cli.subprocess, "Popen", side_effect=start), \
                mock.patch.object(cli, "WORK_PATH", str(self.root / "unused")), \
                contextlib.redirect_stdout(io.StringIO()):
            if status:
                with self.assertRaises(subprocess.CalledProcessError):
                    cli.run_custom_chat(args)
                save.assert_not_called()
            else:
                cli.run_custom_chat(args)
                save.assert_called_once_with(args.request_rate, args.npu_num, blank_missing=True)
        self.assertFalse(Path(calls[0][0][1]).exists())
        self.assertEqual(self.data.read_bytes(), self.raw)
        self.assertFalse((self.root / "unused").exists())
        return calls

    def test_perf_with_raw_path_and_repeat(self):
        calls = self.run_client(self.chat("--concurrency", "10", "--output_len", "2048",
                                          "--data_num", "2", "--repeat", "2", "--spec-decode"))
        self.assertEqual(len(calls), 2)
        command, source = calls[0]
        self.assertEqual(command[0], "ais_bench")
        self.assertEqual(command[command.index("-m") + 1], "perf")
        self.assertEqual(command[command.index("--num-prompts") + 1], "2")
        self.assertEqual(command[command.index("--num-warmups") + 1], "0")
        self.assertEqual(command.count("--spec-decode"), 1)
        self.assertIn(repr(str(self.data.resolve())), source)
        for fragment in ("type=CustomDataset", "type=CorpusQAPromptTemplate", "'stream': True",
                         "'max_out_len': 2048", "'batch_size': 10", "'enable_thinking': False",
                         "'ignore_eos': False"):
            self.assertIn(fragment, source)
        self.assertNotIn("top_k", source)

    def test_all_rows_and_non_streaming(self):
        command, source = self.run_client(self.chat("--test_type", "text", "--enable_think",
                                                    "--request_rate", "1.5"))[0]
        self.assertNotIn("--num-prompts", command)
        self.assertNotIn("--spec-decode", command)
        self.assertIn("'stream': False", source)
        self.assertIn("'enable_thinking': True", source)
        self.assertIn("'request_rate': 1.5", source)

    def test_fixed_lengths(self):
        for separator in ("_", "-"):
            args = self.chat(f"--input{separator}len", "4096", f"--output{separator}len", "2048")
            _, source = self.run_client(args)[0]
            self.assertIn("fixed_chat_template.FixedLengthChatTemplate", source)
            self.assertIn("'input_len': 4096", source)
            self.assertIn("'max_out_len': 2048", source)
            self.assertIn("'ignore_eos': True", source)

    def test_adjust_last_user_only(self):
        class Tokenizer:
            def encode(self, text, **kwargs):
                return list(text)

            def decode(self, tokens, **kwargs):
                return "".join(tokens)

            def apply_chat_template(self, messages, **kwargs):
                return [0] * (2 + sum(len(m["content"]) for m in messages))

        corpus = types.ModuleType("corpusqa")
        corpus.CorpusQAPromptTemplate = type("Base", (), {"generate_item": lambda self, row: row})
        transformers = types.ModuleType("transformers")
        transformers.AutoTokenizer = mock.Mock()
        transformers.AutoTokenizer.from_pretrained.return_value = Tokenizer()
        with mock.patch.dict(sys.modules, {"ais_bench.benchmark.datasets.corpusqa": corpus,
                                           "transformers": transformers, "torch": types.ModuleType("torch")}):
            from fixed_chat_template import FixedLengthChatTemplate
            history = [{"role": role, "content": "x"} for role in ("system", "user", "assistant")]
            row = {"prompt": history + [{"role": "user", "content": "abc"}]}
            for target, expected in ((7, "ab"), (8, "abc"), (12, "abcabca")):
                result = FixedLengthChatTemplate("local", target, False).generate_item(row)
                self.assertEqual(result["prompt"][:-1], history)
                self.assertEqual(result["prompt"][-1]["content"], expected)
                self.assertEqual(row["prompt"][-1]["content"], "abc")
            with self.assertRaisesRegex(ValueError, "no room"):
                FixedLengthChatTemplate("local", 5, False).generate_item(row)

    def test_failure_stops_repeats_and_cleans_up(self):
        self.assertEqual(len(self.run_client(self.chat("--repeat", "2"), status=1)), 1)
