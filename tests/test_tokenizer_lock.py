"""The HF fast tokenizer raises "Already borrowed" when used from several threads at once. Needs only the tokenizer
(CPU), not the model."""
import threading

import pytest

pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from piston.runner import DEFAULT_MODEL, DEFAULT_REVISION, Runner  # noqa: E402


def test_encode_and_decode_from_many_threads_do_not_collide():
    runner = Runner.__new__(Runner)  # skip the model load: encode/detokenizer touch only the tokenizer and its lock
    runner.tokenizer = transformers.AutoTokenizer.from_pretrained(DEFAULT_MODEL, revision=DEFAULT_REVISION)
    runner.tokenizer_lock = threading.Lock()
    messages = [{"role": "user", "content": "Tell me about tokenizers. " * 50}]
    ids = runner.tokenizer.encode("The quick brown fox jumps over the lazy dog. " * 40)
    errors: list[BaseException] = []
    start = threading.Barrier(17)

    def encode_loop():
        start.wait()
        try:
            for _ in range(40):
                runner.encode(messages)
        except BaseException as e:
            errors.append(e)

    def decode_loop():
        start.wait()
        try:
            for _ in range(5):
                detok = runner.detokenizer()
                for i in ids:
                    detok.feed(i)
                detok.flush()
        except BaseException as e:
            errors.append(e)

    threads = [threading.Thread(target=encode_loop) for _ in range(16)] + [threading.Thread(target=decode_loop)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors, errors[:3]
