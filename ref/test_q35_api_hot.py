import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import q35_api_hot as api


class Stream(unittest.TestCase):
    def replay(self, backend, response, ids=(9, 11)):
        wire = b"".join(b"data: " + (b"[DONE]" if event is None else json.dumps(event).encode()) + b"\n\n"
                        for event in response)
        gate = SimpleNamespace(wait=lambda: None)
        args = SimpleNamespace(backend=backend, port=18195, model="qwen4-35b-native")
        with patch("urllib.request.urlopen", return_value=io.BytesIO(wire)) as connection:
            try:
                result = api.measure(args, [{"role": "user", "content": "test"}], list(ids), gate)
                sent = connection.call_args.args[0]
                return result, sent.full_url, json.loads(sent.data)
            except RuntimeError:
                raise

    @staticmethod
    def timings(cache=0):
        return dict(prompt_n=2-cache, cache_n=cache, prompt_per_second=3.2, predicted_n=128, predicted_per_second=1.5)

    def test_llama_native_ids_and_length_stop(self):
        result, url, body = self.replay("llama", [
            {"content": "a", "stop": False},
            {"content": "b", "stop": False},
            {"content": "", "stop": True, "stop_type": "limit", "timings": self.timings()},
        ])
        self.assertTrue(url.endswith("/completion"))
        self.assertEqual(body["prompt"], [9, 11])
        self.assertIs(body["cache_prompt"], False)
        self.assertEqual(result["generated"], 128)

    def test_sfnx_sse_usage(self):
        result, url, body = self.replay("sfnx", [
            {"choices": [{"delta": {"content": text}}]} for text in ("a", "b")
        ] + [
            {"choices": [{"delta": {}, "finish_reason": "length"}]},
            {"choices": [], "usage": {"completion_tokens": 128, "prompt_tokens": 2}, "timings": self.timings()},
            None,
        ])
        self.assertTrue(url.endswith("/v1/chat/completions"))
        self.assertEqual(body["temperature"], 0)
        self.assertEqual(result["prompt_n"], 2)

    def test_rejects_early_eos_and_wrong_prompt_count(self):
        events = [{"content": "a"}, {"content": "b"}]
        for stop, prompt, err in (("eos", [9, 11], "incomplete"), ("limit", [9], "wrong token counts")):
            with self.assertRaisesRegex(RuntimeError, err):
                self.replay("llama", events + [{"stop": True, "stop_type": stop, "timings": self.timings()}], prompt)


if __name__ == "__main__":
    unittest.main()
