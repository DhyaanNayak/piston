"""SlotEngine tests (Milestone 6): slot cache, CUDA-graph record/replay, bucket boundaries, the NaN-poisoned-slot hazard.

Need torch, CUDA, transformers and the cached model. SlotEngine is GPU-thread-only and runs inside inference_mode in
production, so the whole module does too (an autouse module fixture), single-threaded: the engine is driven directly.
"""
import json
import logging

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from dyno.load import load_prompts  # noqa: E402
from piston.model import FastModel  # noqa: E402
from piston.slots import MIN_WINDOW, PAD_TOKEN, PREFILL_BUCKETS, SlotEngine, _buckets, summarize  # noqa: E402
from test_piston_batch import first_diff, top2_margin  # noqa: E402
from test_piston_prefix_cache import system_text  # noqa: E402
from test_piston_runner import GOLDEN, NEAR_TIE, runner  # noqa: E402,F401

pytestmark = pytest.mark.gpu

SLOTS, SLOT_TOKENS = 8, 512  # two attention windows (256, 512), four batch buckets (1, 2, 4, 8)


@pytest.fixture(scope="module", autouse=True)
def _inference_mode():
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    with torch.inference_mode():
        yield


@pytest.fixture(scope="module")
def fast(runner):
    return FastModel(runner.model, 1024)


@pytest.fixture(scope="module")
def engines(fast):
    """(graph engine, eager engine over the same weights), both warmed/idle. Tests reset them before use."""
    graph = SlotEngine(fast, SLOTS, SLOT_TOKENS, use_graphs=True)
    graph.warm()
    return graph, SlotEngine(fast, SLOTS, SLOT_TOKENS, use_graphs=False)


@pytest.fixture
def graph_engine(engines):
    engines[0].reset()
    return engines[0]


@pytest.fixture
def eager_engine(engines):
    engines[1].reset()
    return engines[1]


def prompt_ids(runner, i):
    return runner.encode(load_prompts(None)[i]["messages"])


def long_ids(runner, n=250):
    """A natural-text prompt of n tokens (varied, so the continuation depends on every attended column)."""
    return runner.encode([{"role": "user", "content": system_text(3, 40)}])[:n]


def assert_logits_near_hf(runner, prompt, got, logits):
    """logits[k] (the engine's logits choosing got[k]) equals HF's for prompt + got[:k], up to fp16 rounding."""
    for k, ours in enumerate(logits):
        hf = runner.model(torch.tensor([list(prompt) + got[:k]], device=runner.device)).logits[0, -1]
        assert (hf.float() - ours.float()).abs().max() < 0.25, k


def top2_gap(logits_row):
    top = logits_row.float().topk(2).values.tolist()
    return top[0] - top[1]


def generate(engine, prompt, max_tokens, eos=frozenset(), logits_out=None):
    """Greedy decode of one prompt in slot 0. Returns (token ids without the stop token, top-2 logit margin of the step
    that chose each token, the stop step included). With `logits_out`, a clone of every step's logits row is appended."""
    out, margins = [], []

    def take(logits, summary):
        margins.append(top2_gap(logits[0]))
        if logits_out is not None:
            logits_out.append(logits[0].clone())
        return summary[0, 0].item()

    logits, summary, keys, values = engine.prefill([prompt])
    token = take(logits, summary)
    engine.load(0, keys, values, 0, len(prompt))
    length = len(prompt)
    while token not in eos:
        out.append(token)
        if len(out) >= max_tokens:
            break
        logits, summary = engine.step([token], [length])
        length += 1
        token = take(logits, summary)
    return out, margins


def assert_near_hf(runner, prompt, got, n):
    """`got` is HF's own greedy continuation of `prompt`, or first differs from it at a top-2 gap <= NEAR_TIE. Needed
    where both sides of a comparison share the code under test (graph vs eager use the same window choice)."""
    from piston.sequence import Sequence

    ref = list(runner.generate(Sequence(list(prompt), n)))
    d = first_diff(got, ref)
    assert d is None or top2_margin(runner, list(prompt) + got[:d]) <= NEAR_TIE, (d, len(got), len(ref))


def run_rows(engine, prompts, joins, steps):
    """Greedy decode rows that join at the given steps (sorted; row i owns slot i, nobody leaves, stop tokens ignored).
    Returns (token lists, per-step logits clones)."""
    toks, lengths, last, history = [[] for _ in prompts], [], [], []
    for s in range(steps):
        for i, (p, j) in enumerate(zip(prompts, joins)):
            if j == s:
                _, summary, keys, values = engine.prefill([p])
                engine.load(i, keys, values, 0, len(p))
                lengths.append(len(p))
                last.append(summary[0, 0].item())
                toks[i].append(last[i])
        logits, summary = engine.step(list(last), list(lengths))
        history.append(logits.clone())
        for i in range(len(last)):
            lengths[i] += 1
            last[i] = summary[0, i].item()
            toks[i].append(last[i])
    return toks, history


# --- pure helpers ---

def test_buckets():
    assert _buckets(1, 8) == [1, 2, 4, 8]
    assert _buckets(1, 5) == [1, 2, 4, 5]
    assert _buckets(1, 1) == [1]
    assert _buckets(256, 256) == [256]
    assert _buckets(256, 512) == [256, 512]
    assert _buckets(256, 1000) == [256, 512, 1000]


def test_summarize_picks_argmax_and_flags_nonfinite_rows():
    logits = torch.tensor([
        [0.0, 3.0, 1.0],
        [0.0, float("nan"), 1.0],
        [float("inf"), 0.0, 1.0],
        [0.0, float("-inf"), 2.0],
        [1.0, 2.0, 0.5],
    ])
    out = summarize(logits)
    assert out.dtype == torch.long and out.shape == (2, 5)
    assert out[1].tolist() == [0, 1, 1, 1, 0]
    assert out[0, 0].item() == 1 and out[0, 4].item() == 1  # finite rows: the argmax


# --- construction and bounds ---

def test_engine_rejects_impossible_geometry(fast):
    for batch, tokens in ((0, 64), (1, 1), (1, 0)):
        with pytest.raises(ValueError, match="max_batch must be >= 1 and slot_tokens >= 2"):
            SlotEngine(fast, batch, tokens)
    with pytest.raises(ValueError, match="rotary table"):
        SlotEngine(fast, 1, fast.max_positions + 1)
    SlotEngine(fast, 1, 2, use_graphs=False)  # the smallest legal slot


def test_engine_geometry_for_small_slots(fast):
    e = SlotEngine(fast, 3, 100, use_graphs=False)
    assert e.windows == [100] and e.batch_buckets == [1, 2, 3]
    assert list(e._prefill_in) == [32, 64]  # only prefill buckets that fit a slot
    assert MIN_WINDOW == 256 and PREFILL_BUCKETS == (32, 64, 128, 256)


def test_step_refuses_rows_beyond_max_batch_or_slot_tokens(graph_engine):
    e = graph_engine
    with pytest.raises(ValueError, match="exceeds"):
        e.step([PAD_TOKEN] * (SLOTS + 1), [1] * (SLOTS + 1))
    with pytest.raises(ValueError, match="exceeds"):
        e.step([PAD_TOKEN], [SLOT_TOKENS])  # position == slot_tokens has no column
    e.step([PAD_TOKEN], [SLOT_TOKENS - 1])  # the last column is fine
    e.step([PAD_TOKEN] * SLOTS, [1] * SLOTS)


def test_load_refuses_more_than_a_slot_holds(graph_engine, runner):
    e = graph_engine
    _, _, keys, values = e.prefill([[PAD_TOKEN] * SLOT_TOKENS])  # eager path: longer than every prefill bucket
    e.load(0, keys, values, 0, SLOT_TOKENS)  # exactly full: allowed
    with pytest.raises(ValueError, match="do not fit"):
        e.load(0, keys, values, 0, SLOT_TOKENS + 1)


# --- graphs: warm, replay, record failure ---

def test_warm_records_every_graph_and_serving_only_replays(engines, runner):
    e = engines[0]
    e.reset()
    want = len(PREFILL_BUCKETS) + len(e.windows) * len(e.batch_buckets)
    assert len(e._graphs) == want and e.use_graphs
    ids = prompt_ids(runner, 0)
    before = (e.replays, e.eager_runs, len(e._graphs))
    _, summary, keys, values = e.prefill([ids])  # one prompt that fits a bucket: replay
    e.load(0, keys, values, 0, len(ids))
    e.step([summary[0, 0].item()], [len(ids)])  # (1 row, window 256): replay
    assert (e.replays, e.eager_runs, len(e._graphs)) == (before[0] + 2, before[1], before[2])
    e.prefill([ids, ids])  # a group: eager, no new graph
    e.prefill([[PAD_TOKEN] * (PREFILL_BUCKETS[-1] + 1)])  # longer than the largest bucket: eager
    assert (e.replays, e.eager_runs, len(e._graphs)) == (before[0] + 2, before[1] + 2, before[2])


def test_warm_leaves_every_slot_zeroed(fast):
    e = SlotEngine(fast, 2, 256, use_graphs=False)
    e.keys.fill_(1.0)
    e.values.fill_(float("nan"))
    e.warm()
    assert not e.keys.any() and not e.values.any()


def test_graph_replay_is_bit_identical_to_the_eager_forward_across_buckets(runner, graph_engine, eager_engine):
    """Strict: three rows (batch bucket 4 with a dummy row), joining and growing to 5 rows (bucket 8), crossing no
    window; every step's logits equal exactly because the graph replays the very kernels of the eager forward."""
    prompts = [prompt_ids(runner, i) for i in range(5)]
    joins = [0, 0, 0, 3, 6]
    tg, lg = run_rows(graph_engine, prompts, joins, 30)
    te, le = run_rows(eager_engine, prompts, joins, 30)
    assert tg == te
    assert all(torch.equal(a, b) for a, b in zip(lg, le))
    assert graph_engine.replays > 0


def test_row_crossing_the_window_boundary_255_to_256(runner, graph_engine, eager_engine):
    ids = long_ids(runner)  # positions 250..289 cross 256
    ref_l, got_l = [], []
    got, _ = generate(graph_engine, ids, 40, logits_out=got_l)
    ref, _ = generate(eager_engine, ids, 40, logits_out=ref_l)
    assert len(got) == 40 and got == ref
    assert all(torch.equal(a, b) for a, b in zip(got_l, ref_l))
    assert_near_hf(runner, ids, got, 40)  # positions 256.. attend their own column only if the window grew to 512
    assert_logits_near_hf(runner, ids, got, got_l)
    keys = set(graph_engine._graphs)
    assert ("step", 1, 256) in keys and ("step", 1, 512) in keys


def test_unwarmed_engine_records_on_first_use_and_matches_eager(fast, runner, eager_engine):
    """No warm(): the first step of each bucket runs eagerly, is recorded, and later ones replay; across the window
    boundary the new window records lazily too."""
    e = SlotEngine(fast, 2, SLOT_TOKENS, use_graphs=True)
    ids = long_ids(runner)
    got, _ = generate(e, ids, 30)
    ref, _ = generate(eager_engine, ids, 30)
    assert got == ref
    assert_near_hf(runner, ids, got, 30)
    assert e.eager_runs > 0 and e.replays > 0
    assert ("step", 1, 256) in e._graphs and ("step", 1, 512) in e._graphs


def test_recording_failure_makes_warm_raise_and_leaves_a_sound_eager_engine(fast, runner, eager_engine, monkeypatch, caplog):
    """warm is the start-up path: an engine asked for graphs must not come up without them (a run labelled "graph"
    would silently measure the slow path). The failure is logged once, and the engine it leaves is still correct."""
    prompt = prompt_ids(runner, 1)
    ref, _ = generate(eager_engine, prompt, 40)

    def refuse(*a, **kw):
        raise RuntimeError("capture refused")

    monkeypatch.setattr(torch.cuda, "graph", refuse)
    e = SlotEngine(fast, 2, 256, use_graphs=True)
    with caplog.at_level(logging.ERROR, logger="piston.slots"):
        with pytest.raises(RuntimeError, match="recording the CUDA graphs failed"):
            e.warm()
        assert not e.keys.any() and not e.values.any()  # warm zeroed its dummy writes before raising
        got, _ = generate(e, prompt, 40)
    assert got == ref
    assert e.use_graphs is False and not e._graphs and e.replays == 0
    failures = [r for r in caplog.records if "recording a CUDA graph failed" in r.getMessage()]
    assert len(failures) == 1 and failures[0].name == "piston.slots" and failures[0].exc_info  # logged once, with the traceback


def test_recording_failure_when_the_graph_object_cannot_be_built(fast, runner, eager_engine, monkeypatch, caplog):
    prompt = prompt_ids(runner, 2)
    ref, _ = generate(eager_engine, prompt, 20)

    def refuse():
        raise RuntimeError("no graphs here")

    monkeypatch.setattr(torch.cuda, "CUDAGraph", refuse)
    e = SlotEngine(fast, 1, 256, use_graphs=True)
    with caplog.at_level(logging.ERROR, logger="piston.slots"):
        got, _ = generate(e, prompt, 20)
    assert got == ref and e.use_graphs is False


def test_failure_inside_the_capture_drops_every_earlier_graph_and_serves_eagerly(fast, runner, eager_engine, caplog):
    """The forward itself raises while the stream is capturing (the realistic failure: an op that is illegal in a
    capture). The first recording succeeded; the second fails: all graphs are dropped, results stay correct."""
    prompt = prompt_ids(runner, 3)
    ref, _ = generate(eager_engine, prompt, 50)
    model = FastModel(runner.model, 512)
    real = model.decode_step
    captures = {"n": 0}

    def decode_step(*a, **kw):
        if torch.cuda.is_current_stream_capturing():
            captures["n"] += 1
            if captures["n"] == 2:
                raise RuntimeError("illegal during capture")
        return real(*a, **kw)

    model.decode_step = decode_step
    e = SlotEngine(model, 2, 512, use_graphs=True)
    # 1-row prefill records ("prefill", size) (no decode_step involved); ("step", 1, 256) is capture 1 of decode_step;
    # window 512 (second decode capture) fails
    long_prompt = long_ids(runner)
    ref_long, _ = generate(eager_engine, long_prompt, 30)
    with caplog.at_level(logging.ERROR, logger="piston.slots"):
        got, _ = generate(e, long_prompt, 30)
        assert got == ref_long
        assert e.use_graphs is False and not e._graphs
        before = e.replays
        got2, _ = generate(e, prompt, 50)
    assert got2 == ref and e.replays == before  # nothing replays any more
    assert sum("recording a CUDA graph failed" in r.getMessage() for r in caplog.records) == 1
    assert torch.cuda.is_available() and not torch.cuda.is_current_stream_capturing()


# --- the slot cache ---

def load_rows(engine, prompts):
    """Prefill each prompt alone into slots 0.. ; returns (first tokens, lengths)."""
    tokens, lengths = [], []
    for i, p in enumerate(prompts):
        _, summary, keys, values = engine.prefill([p])
        engine.load(i, keys, values, 0, len(p))
        tokens.append(summary[0, 0].item())
        lengths.append(len(p))
    return tokens, lengths


@pytest.mark.parametrize("which", ["graph", "eager"])
def test_clear_is_what_makes_a_reused_slot_finite(runner, engines, which):
    """The NaN-poisoned-slot hazard (SlotEngine.clear, FastModel.new_cache): a row that produced NaN leaves NaN in its
    slot; the next, shorter row in that slot gives those columns attention weight 0, and 0 x NaN is NaN. Shown on
    the engine: NaN in the values beyond a short row's length makes ITS logits non-finite, the batch-mate in the next
    slot is untouched, and clear() (then reloading the row) restores bit-identical logits."""
    e = engines[0 if which == "graph" else 1]
    e.reset()
    prompts = [prompt_ids(runner, 4), prompt_ids(runner, 5)]
    tokens, lengths = load_rows(e, prompts)
    clean, _ = e.step(tokens, lengths)
    clean = clean.clone()  # slot columns written by this step are rewritten identically on every rerun below

    e.values[:, 1, :, lengths[1] + 3 :] = float("nan")  # stale NaN beyond slot 1's row, inside the window
    logits, summary = e.step(tokens, lengths)
    assert summary[1].tolist() == [0, 1] and not torch.isfinite(logits[1]).all()
    assert torch.equal(logits[0], clean[0])  # the batch-mate does not notice

    e.clear(1)
    assert not e.keys[:, 1].any() and not e.values[:, 1].any()
    assert e.keys[:, 0].any()  # only that slot was zeroed
    _, _, keys, values = e.prefill([prompts[1]])
    e.load(1, keys, values, 0, lengths[1])
    again, summary = e.step(tokens, lengths)
    assert summary[1].tolist() == [0, 0] and torch.equal(again, clean)


def test_unwritten_columns_with_finite_garbage_do_not_change_logits(runner, eager_engine):
    """Why the zero fill is about NaN only: finite junk beyond a row's length is weighted by exactly 0."""
    e = eager_engine
    prompts = [prompt_ids(runner, 6)]
    tokens, lengths = load_rows(e, prompts)
    clean, _ = e.step(tokens, lengths)
    clean = clean.clone()
    e.keys[:, 0, :, lengths[0] + 1 :] = 1e3
    e.values[:, 0, :, lengths[0] + 1 :] = -1e3
    dirty, _ = e.step(tokens, lengths)
    assert torch.equal(dirty, clean)


def test_move_copies_exactly_the_row_and_decodes_identically(runner, eager_engine):
    e = eager_engine
    ids = prompt_ids(runner, 7)
    n = len(ids)
    _, summary, keys, values = e.prefill([ids])
    token = summary[0, 0].item()
    e.load(0, keys, values, 0, n)
    ref, _ = e.step([token], [n])
    ref = ref.clone()

    e.reset()
    e.keys[:, 0].fill_(7.0)  # a recognisable stale destination, longer than the row
    e.values[:, 0].fill_(7.0)
    e.load(5, keys, values, 0, n)
    e.move(5, 0, n)
    assert torch.equal(e.keys[:, 0, :, :n], e.keys[:, 5, :, :n]) and torch.equal(e.values[:, 0, :, :n], e.values[:, 5, :, :n])
    assert (e.keys[:, 0, :, n:] == 7.0).all()  # columns past `length` are not touched
    moved, _ = e.step([token], [n])
    assert torch.equal(moved, ref)


# --- golden policy (docs/benchmarking.md): graph == no-graph strictly; against the golden file only within near-ties ---

def test_every_dyno_prompt_graph_equals_eager_and_matches_golden_within_near_ties(runner, graph_engine, eager_engine):
    golden = json.loads(GOLDEN.read_text())["prompts"]
    prompts = load_prompts(None)
    assert len(prompts) == 20
    diverged = []
    for p in prompts:
        ids = runner.encode(p["messages"])
        eos = runner.eos_ids
        got, got_margins = generate(graph_engine, ids, p["max_tokens"], eos)
        ref, _ = generate(eager_engine, ids, p["max_tokens"], eos)
        assert got == ref, (p["id"], first_diff(got, ref))  # strict: the same forward with and without graphs
        d = first_diff(got, golden[p["id"]]["ids"][: p["max_tokens"]])
        if d is not None:
            diverged.append((p["id"], d, got_margins[d]))  # margin of the engine's own logits at the step choosing token d
    print(f"\nengine vs golden: {len(diverged)} of {len(prompts)} prompts diverge (id, first position, own top-2 margin):")
    for d in diverged:
        print(f"  {d[0]} pos {d[1]} margin {d[2]:.4f}")
    assert not [d for d in diverged if d[2] > NEAR_TIE], diverged
