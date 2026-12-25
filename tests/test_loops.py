# SPDX-License-Identifier: MIT
"""The loop rule: repeat_share, stop_point, and LoopStop agreeing with it."""

import pytest
import torch

from spellbreaker.evals import generate, loops


def test_repeat_share_needs_a_full_ngram():
    assert loops.repeat_share([]) == 0.0
    assert loops.repeat_share(list(range(loops.NGRAM - 1))) == 0.0


def test_repeat_share_counts_duplicate_ngrams():
    tokens = [1] * 16  # 9 eight-grams, all the same
    assert loops.repeat_share(tokens) == 1 - 1 / 9


def test_unique_tokens_never_stop():
    assert loops.stop_point(list(range(2000))) == (None, False)


def test_short_reply_never_stops():
    assert loops.stop_point([7] * (loops.WINDOW - 1)) == (None, False)


def test_tight_loop_is_degenerate_at_the_first_check():
    stop, degenerate = loops.stop_point([i % 16 for i in range(1000)])
    assert stop == loops.WINDOW
    assert degenerate


def test_loose_loop_is_cut_without_being_degenerate():
    # A period of 64: about 74% of the window's 8-grams repeat, above
    # EARLY_STOP but below DEGENERATE, so the rule waits one more window.
    stop, degenerate = loops.stop_point([i % 64 for i in range(2000)])
    assert stop is not None
    assert not degenerate
    assert stop >= loops.WINDOW * 2


def test_loop_stop_matches_stop_point():
    tokens = [i % 16 for i in range(loops.WINDOW)]
    prompt_length = 4
    stopper = loops.LoopStop(prompt_length)
    ids = torch.tensor([[0] * prompt_length + tokens])
    done = stopper(ids, None)
    assert done.tolist() == [True]
    assert stopper.stopped[0] == loops.WINDOW
    assert 0 in stopper.degenerate
    expected_stop, expected_degenerate = loops.stop_point(tokens)
    assert (stopper.stopped[0], 0 in stopper.degenerate) == (expected_stop, expected_degenerate)


def long_period_loop():
    """Prose, then a 140-token paragraph repeated verbatim: a period the 256-token window
    cannot see (about 44% of its 8-grams repeat)."""
    import random

    rng = random.Random(1)
    paragraph = [rng.randrange(50000) for _ in range(140)]
    return [rng.randrange(50000) for _ in range(300)] + paragraph * 60


def test_long_period_loop_is_degenerate_at_a_long_window():
    tokens = long_period_loop()
    stop, degenerate = loops.stop_point(tokens)
    assert degenerate and stop % loops.LONG_STRIDE == 0
    assert stop >= min(loops.LONG_WINDOWS)
    assert max(loops.repeat_share(tokens[e - loops.WINDOW:e])  # the short window never fires
               for e in range(loops.WINDOW, stop + 1, loops.STRIDE)) < loops.EARLY_STOP
    watch = loops.LoopWatch()
    for start in range(0, len(tokens), 37):
        if watch.extend(tokens[start:start + 37]):
            break
    assert (watch.stop, watch.degenerate) == (stop, degenerate)


def test_loop_stop_sees_the_long_window():
    tokens = long_period_loop()
    stop, _ = loops.stop_point(tokens)
    prompt_length = 5
    stopper = loops.LoopStop(prompt_length)
    for n in range(1, len(tokens) + 1):  # called once per generated token
        if stopper(torch.tensor([[9] * prompt_length + tokens[:n]]), None).item():
            break
    assert stopper.stopped[0] == stop and 0 in stopper.degenerate


def test_a_thousand_token_period_is_a_doom_loop():
    """Inkling 2 Mini repeated 811- and 1,000-token passages to its 1M-token context:
    beyond the 4,096-token window's reach, caught by the 16,384-token one."""
    import random

    rng = random.Random(2)
    passage = [rng.randrange(50000) for _ in range(1000)]
    tokens = [rng.randrange(50000) for _ in range(500)] + passage * 40
    stop, degenerate = loops.stop_point(tokens)
    assert degenerate and stop >= 16384
    assert loops.doom_loop(tokens[:stop])
    watch = loops.LoopWatch()
    for start in range(0, len(tokens), 53):
        if watch.extend(tokens[start:start + 53]):
            break
    assert (watch.stop, watch.degenerate) == (stop, degenerate)


def test_a_short_loop_is_not_a_doom_loop():
    tokens = [i % 16 for i in range(1000)]
    stop, degenerate = loops.stop_point(tokens)
    assert degenerate and not loops.doom_loop(tokens[:stop])


def test_a_ten_thousand_token_period_is_a_doom_loop():
    """Strength-2 edits of Inkling 2 Mini looped past the 16,384-token window for a day:
    a 6,000-token passage repeated is caught by the 65,536-token window, checked every
    4,096 tokens, while streaming as on the whole reply."""
    import random

    rng = random.Random(3)
    passage = [rng.randrange(50000) for _ in range(6000)]
    tokens = [rng.randrange(50000) for _ in range(700)] + passage * 14
    stop, degenerate = loops.stop_point(tokens)
    assert degenerate and stop >= 65536 and stop % 4096 == 0
    assert loops.doom_loop(tokens[:stop])
    watch = loops.LoopWatch()
    for start in range(0, len(tokens), 997):
        if watch.extend(tokens[start : start + 997]):
            break
    assert (watch.stop, watch.degenerate) == (stop, True)


def test_long_healthy_text_is_not_a_loop():
    import random

    rng = random.Random(4)
    tokens = [rng.randrange(50000) for _ in range(70000)]
    assert loops.stop_point(tokens) == (None, False)


def test_noisy_permuting_long_loop_stops_early_in_lockstep():
    """Noisy/permuting loops stay below 0.85 on exact 8-grams yet saturate 4-grams while
    repeating >55% of 8-grams across 2,048 tokens; stop_point, LoopWatch, and LoopStop
    must all catch it at the same token."""
    import random

    rng = random.Random(7)
    # A 140-token paragraph repeated with 1 fresh unique token injected every 48 tokens:
    # short 256-token window stays below EARLY_STOP (~0.40), 2,048-token 8-gram stays strictly
    # below LONG_DEGENERATE (~0.75) yet >= 0.55, while 4-gram exceeds NOISY_LONG_4GRAM (~0.87).
    paragraph = [1000 + j for j in range(140)]
    prefix = [rng.randrange(20000, 50000) for _ in range(256)]
    body = []
    for i in range(2600):
        body.append(paragraph[i % len(paragraph)])
        if i % 48 == 47:
            body.append(90000 + i)
    tokens = prefix + body
    assert loops.repeat_share(tokens[256:2304], ngram=4) >= loops.NOISY_LONG_4GRAM
    assert loops.NOISY_LONG_8GRAM <= loops.repeat_share(tokens[256:2304], ngram=8) < loops.LONG_DEGENERATE

    stop, degenerate = loops.stop_point(tokens)
    assert degenerate and stop is not None and stop <= 4096
    watch = loops.LoopWatch()
    for start in range(0, len(tokens), 41):
        if watch.extend(tokens[start : start + 41]):
            break
    assert (watch.stop, watch.degenerate) == (stop, degenerate)

    prompt_len = 4
    stopper = loops.LoopStop(prompt_len)
    for n in range(1, stop + 1):
        if stopper(torch.tensor([[1] * prompt_len + tokens[:n]]), None).item():
            break
    assert stopper.stopped[0] == stop and 0 in stopper.degenerate


def _naive_repeat_share(tokens: list[int], ngram: int = loops.NGRAM) -> float:
    grams = [tuple(tokens[i : i + ngram]) for i in range(len(tokens) - ngram + 1)]
    if not grams:
        return 0.0
    return 1 - len(set(grams)) / len(grams)


def _naive_long_loop(tokens: list[int], end: int) -> bool:
    if end % loops.LONG_STRIDE:
        return False
    for w, every in loops.LONG_WINDOWS.items():
        if end >= w and end % every == 0:
            sl = tokens[end - w : end]
            share8 = _naive_repeat_share(sl)
            if share8 >= loops.LONG_DEGENERATE:
                return True
            if w in loops.NOISY_LONG_WINDOWS and share8 >= loops.NOISY_LONG_8GRAM:
                if _naive_repeat_share(sl, ngram=loops.NOISY_LONG_NGRAM) >= loops.NOISY_LONG_4GRAM:
                    return True
    return False


def _naive_stop_point(tokens: list[int]) -> tuple[int | None, bool]:
    suspect = None
    for end in range(loops.WINDOW, len(tokens) + 1, loops.STRIDE):
        share = _naive_repeat_share(tokens[end - loops.WINDOW : end])
        if share >= loops.DEGENERATE or _naive_long_loop(tokens, end):
            return end, True
        if suspect is None and share >= loops.EARLY_STOP:
            suspect = end
        if suspect is not None and end - suspect >= loops.WINDOW:
            return end, False
    return None, False


def test_incremental_loop_rule_bit_exact_parity_against_naive():
    import random

    rng = random.Random(12345)
    streams = [
        # Healthy prose
        [rng.randrange(50000) for _ in range(5000)],
        # Tight loop after prefix
        [rng.randrange(50000) for _ in range(300)] + [rng.randrange(20) for _ in range(12)] * 50,
        # Loose loop triggering suspect -> non-degenerate cut
        [rng.randrange(50000) for _ in range(100)] + [i % 64 for i in range(1500)],
        # 2048-window long loop (period 140)
        [rng.randrange(50000) for _ in range(250)] + [rng.randrange(50000) for _ in range(140)] * 30,
        # 4096-window long loop (period 420)
        [rng.randrange(50000) for _ in range(200)] + [rng.randrange(50000) for _ in range(420)] * 16,
        # Out-of-range tokens (negative & >= 2^21) mixed with normal tokens -> tuple fallback
        [(-5 if i % 17 == 0 else (1 << 22) + (i % 9) if i % 13 == 0 else i % 15) for i in range(900)],
        # Out-of-range healthy stream
        [-(i + 1) if i % 2 == 0 else (1 << 23) + i for i in range(3000)],
    ]
    # Add noisy 4-gram/8-gram loop at 4096 window
    p4k = [2000 + j for j in range(260)]
    noisy4k = [rng.randrange(30000, 50000) for _ in range(300)]
    for i in range(5200):
        noisy4k.append(p4k[i % len(p4k)])
        if i % 40 == 39:
            noisy4k.append(80000 + i)
    streams.append(noisy4k)

    for tokens in streams:
        expected = _naive_stop_point(tokens)
        assert loops.stop_point(tokens) == expected
        for chunk_sz in (1, 17, 32, 33, 257):
            watch = loops.LoopWatch()
            for start in range(0, len(tokens), chunk_sz):
                if watch.extend(tokens[start : start + chunk_sz]):
                    break
            assert (watch.stop, watch.degenerate) == expected

    # Verify repeat_share bit-exactness across ngrams 1..10 and out-of-range tokens
    for sample in (
        [rng.randrange(50000) for _ in range(300)],
        [i % 11 for i in range(300)],
        [-1, 0, 1 << 22, -1, 0, 1 << 22] * 40,
    ):
        for ng in (1, 4, 8, 10):
            assert loops.repeat_share(sample, ngram=ng) == _naive_repeat_share(sample, ngram=ng)


def test_262k_window_doom_loop_and_batched_loop_stop():
    import random

    rng = random.Random(99)
    # 20,000-token passage repeated: misses 65,536 window (share ~0.69 < 0.85), caught by 262,144 window
    passage = [rng.randrange(50000) for _ in range(20000)]
    tokens = [rng.randrange(50000) for _ in range(500)] + passage * 15
    stop, degenerate = loops.stop_point(tokens)
    assert degenerate and stop is not None and stop >= 262144 and stop % 16384 == 0
    assert loops.doom_loop(tokens[:stop])
    assert _naive_repeat_share(tokens[stop - 262144 : stop]) >= loops.LONG_DEGENERATE

    # Batched LoopStop with mixed rows: row 0 tight loop, row 1 loose loop, row 2 healthy
    r0 = [i % 12 for i in range(900)]
    r1 = [i % 64 for i in range(900)]
    r2 = [rng.randrange(50000) for _ in range(900)]
    prompt_len = 6
    stopper = loops.LoopStop(prompt_len)
    full = torch.tensor([[0] * prompt_len + r0, [0] * prompt_len + r1, [0] * prompt_len + r2])
    for n in range(1, 901):
        stopper(full[:, : prompt_len + n], None)
    assert stopper.stopped.get(0) == loops.stop_point(r0)[0] and 0 in stopper.degenerate
    assert stopper.stopped.get(1) == loops.stop_point(r1)[0] and 1 not in stopper.degenerate
    assert 2 not in stopper.stopped and 2 not in stopper.degenerate


def test_loop_watch_extend_raises_after_release():
    w = loops.LoopWatch()
    w.extend([1, 2, 3])
    w.release()
    with pytest.raises(RuntimeError, match="after release"):
        w.extend([4])


def test_sglang_online_loopwatch_aborts_early_and_session_reuse(monkeypatch):
    aborted = []
    loop_tokens = [7, 8, 9, 10] * 120  # 480 tokens; LoopWatch trips at 256

    class AsyncSGLangEngine:
        async def async_generate(self, input_ids, sampling_params, stream=True):
            assert stream is True
            is_loop = input_ids == [99]
            rid = "rid-loop" if is_loop else "rid-clean"
            full = loop_tokens if is_loop else [1, 2, 3, 4]
            step = 32 if is_loop else 2
            for end in range(step, len(full) + 1, step):
                yield {
                    "output_ids": full[:end],
                    "meta_info": {
                        "id": rid,
                        "finish_reason": {"type": "stop"} if end == len(full) else None,
                    },
                }

        def abort_request(self, rid):
            aborted.append(rid)

    class Tok:
        chat_template = ""
        all_special_tokens = []
        all_special_ids = []
        added_tokens_decoder = {}

        def apply_chat_template(self, msgs, **kw):
            return msgs[-1]["content"]

        def __call__(self, texts, add_special_tokens=False):
            return {"input_ids": [[99] if t == "make_loop" else [1] for t in texts]}

        def batch_decode(self, id_lists, skip_special_tokens=False):
            return [f"toks:{len(ids)}" for ids in id_lists]

    rows = generate._run_sglang_on_engine(
        AsyncSGLangEngine(), Tok(), frozenset(), ["clean_prompt", "make_loop"], system=None,
    )
    assert aborted == ["rid-loop"]
    assert rows[0]["finish"] == "stop" and rows[0]["token_ids"] == [1, 2, 3, 4]
    expected_stop, expected_deg = loops.stop_point(loop_tokens)
    assert rows[1]["finish"] == "loop"
    assert rows[1]["degenerate"] == expected_deg
    assert len(rows[1]["token_ids"]) == expected_stop

    # Lazy SGLangSession reuse and use_draft mismatch
    monkeypatch.setattr(generate.subprocess, "Popen", lambda *a, **k: pytest.fail("lazy SGLangSession spawned"))
    with generate.sglang_session("m", gpus=1, draft_model="/draft") as sess:
        assert sess.generate([]) == []
        assert generate.generate_sglang("m", []) == []
        with generate.sglang_session("m", gpus=1, draft_model="/draft") as inner:
            assert inner is sess
        with generate.sglang_session("m", gpus=1, draft_model="/draft", use_draft=False) as no_draft:
            assert no_draft is not sess
