"""Fixed-length inputs for AISBench custom_chat performance tests."""
from ais_bench.benchmark.datasets.corpusqa import CorpusQAPromptTemplate
from transformers import AutoTokenizer

from generate_dataset import _truncate_or_pad_text


class FixedLengthChatTemplate(CorpusQAPromptTemplate):
    def __init__(self, tokenizer_path, input_len, enable_thinking):
        super().__init__()
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
        self.input_len = input_len
        self.enable_thinking = enable_thinking

    def _length(self, messages):
        return len(self.tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_dict=False,
            enable_thinking=self.enable_thinking,
        ))

    def generate_item(self, entry, *args, **kwargs):
        prompt = entry["prompt"]
        if isinstance(prompt, str):
            prompt = [dict(role="user", content=prompt)]
        if isinstance(prompt, dict):
            prompt = [prompt]
        if not prompt or prompt[-1].get("role") != "user":
            raise ValueError("Fixed input requires a final user message")
        text = prompt[-1]["content"]
        if not isinstance(text, str) or not text:
            raise ValueError("Fixed input requires non-empty user text")
        # Never modify the original row or the system prompt and previous turns.
        last = dict(prompt[-1], content="")
        messages = [*prompt[:-1], last]
        budget = self.input_len - self._length(messages)
        if budget < 1:
            raise ValueError(f"--input_len {self.input_len} leaves no room for the last user message")

        # Decode/encode and token merges at the template boundaries can shift
        # the count. Correct against the actual formatted length, or fail.
        for _ in range(6):
            last["content"] = _truncate_or_pad_text(self.tokenizer, text, budget)
            delta = self.input_len - self._length(messages)
            if delta == 0:
                return super().generate_item(dict(entry, prompt=messages), *args, **kwargs)
            budget += delta
            if budget < 1:
                break
        raise ValueError(f"Cannot produce exactly {self.input_len} tokens with this chat template")
