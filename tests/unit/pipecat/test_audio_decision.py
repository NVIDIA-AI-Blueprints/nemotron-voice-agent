# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: D100, D103

import asyncio
import json
from contextlib import asynccontextmanager
from unittest.mock import patch

import pytest
from pipecat.audio.turn.base_turn_analyzer import EndOfTurnState
from pipecat.frames.frames import LLMContextFrame
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection

from nemotron_voice_agent.pipecat.shared.audio_decision import (
    SAMPLE_RATE,
    TURN_OPTIONS,
    AudioDecisionQuestion,
    AudioDecisionUpdate,
    AudioTurnEnd,
    DialogDCNStreamTurnAnalyzer,
    EmotionContextInjector,
    audio_decision_message,
    create_audio_decision_turn_analyzer,
)

EMOTION = AudioDecisionQuestion(
    id="emotion",
    text="How does the user sound?",
    options={
        "frustrated": "Frustrated, annoyed, impatient, or angry.",
        "happy": "Happy, pleased, or cheerful.",
        "neutral": "Neutral and calm.",
    },
)


class _FakeWebSocket:
    def __init__(self, responses: list[dict]):
        self.sent_json: list[dict] = []
        self.sent_audio: list[bytes] = []
        self._responses = list(responses)
        self._audio_received = asyncio.Event()

    async def send(self, payload: str | bytes) -> None:
        if isinstance(payload, str):
            self.sent_json.append(json.loads(payload))
        else:
            self.sent_audio.append(payload)
            self._audio_received.set()

    def __aiter__(self):
        return self

    async def __anext__(self) -> str:
        await self._audio_received.wait()
        if not self._responses:
            await asyncio.sleep(10)
            raise StopAsyncIteration
        return json.dumps(self._responses.pop(0))


def _pcm(ms: int) -> bytes:
    return b"\x00\x00" * int(SAMPLE_RATE * ms / 1000)


def test_streams_turn_and_emotion_audio_only_and_emits_live_updates() -> None:
    async def run() -> None:
        context = LLMContext(
            [
                {"role": "user", "content": "Old user turn"},
                {"role": "assistant", "content": "Old assistant reply"},
            ]
        )
        fake_ws = _FakeWebSocket(
            [
                {
                    "type": "answers",
                    "audio_seconds": 0.4,
                    "latency_ms": 28.0,
                    "answers": [
                        {"id": "turn", "probs": {TURN_OPTIONS[0]: 0.94, TURN_OPTIONS[1]: 0.06}},
                        {
                            "id": "emotion",
                            "probs": {
                                "Frustrated, annoyed, impatient, or angry.": 0.72,
                                "Happy, pleased, or cheerful.": 0.05,
                                "Neutral and calm.": 0.23,
                            },
                        },
                    ],
                }
            ]
        )

        @asynccontextmanager
        async def fake_connect(*_args, **_kwargs):
            yield fake_ws

        updates: list[AudioDecisionUpdate] = []
        ends: list[AudioTurnEnd] = []

        async def on_update(update: AudioDecisionUpdate) -> None:
            updates.append(update)

        async def on_turn_end(end: AudioTurnEnd) -> None:
            ends.append(end)

        analyzer = DialogDCNStreamTurnAnalyzer(
            base_url="http://dialog-dcn:8610",
            context=context,
            threshold=0.9,
            silence_fallback_secs=None,
            history_messages=0,
            extra_questions=(EMOTION,),
            on_update=on_update,
            on_turn_end=on_turn_end,
        )
        analyzer.set_sample_rate(SAMPLE_RATE)

        with patch("nemotron_voice_agent.pipecat.shared.audio_decision.connect", fake_connect):
            assert analyzer.append_audio(_pcm(100), is_speech=True) == EndOfTurnState.INCOMPLETE
            for _ in range(20):
                if updates:
                    break
                await asyncio.sleep(0.01)

            assert len(fake_ws.sent_json) == 1
            start = fake_ws.sent_json[0]
            assert start["messages"] == []
            assert [q["id"] for q in start["questions"]] == ["turn", "emotion"]

            assert len(updates) == 1
            assert updates[0].finished == pytest.approx(0.94)
            assert updates[0].answers["emotion"]["frustrated"] == pytest.approx(0.72)

            assert analyzer.append_audio(_pcm(100), is_speech=False) == EndOfTurnState.COMPLETE
            await asyncio.sleep(0.01)
            assert len(ends) == 1
            assert ends[0].by_model is True
            assert ends[0].finished == pytest.approx(0.94)
            await analyzer.cleanup()

    asyncio.run(run())


def test_audio_decision_message_matches_ui_schema() -> None:
    update = AudioDecisionUpdate(
        audio_seconds=1.25,
        latency_ms=32.0,
        finished=0.88,
        answers={
            "turn": {"finished": 0.88, "not_finished": 0.12},
            "emotion": {"neutral": 0.2, "frustrated": 0.75, "happy": 0.05},
        },
    )

    message = audio_decision_message(update)

    assert message["type"] == "audio-decisions"
    assert message["clip_secs"] == 1.25
    assert message["turn_decision_secs"] == 0.032
    by_name = {decision["name"]: decision for decision in message["decisions"]}
    assert by_name["turn_end"]["drives_turns"] is True
    assert [opt["label"] for opt in by_name["turn_end"]["options"]] == ["finished", "not_finished"]
    assert "drives_turns" not in by_name["emotion"]
    assert [opt["label"] for opt in by_name["emotion"]["options"]] == ["frustrated", "neutral", "happy"]


def test_silence_fallback_ends_turn_when_model_stays_below_threshold() -> None:
    async def run() -> None:
        fake_ws = _FakeWebSocket([])

        @asynccontextmanager
        async def fake_connect(*_args, **_kwargs):
            yield fake_ws

        analyzer = DialogDCNStreamTurnAnalyzer(
            base_url="http://dialog-dcn:8610",
            threshold=0.9,
            silence_fallback_secs=0.2,
        )
        analyzer.set_sample_rate(SAMPLE_RATE)

        with patch("nemotron_voice_agent.pipecat.shared.audio_decision.connect", fake_connect):
            assert analyzer.append_audio(_pcm(100), is_speech=True) == EndOfTurnState.INCOMPLETE
            assert analyzer.append_audio(_pcm(100), is_speech=False) == EndOfTurnState.INCOMPLETE
            assert analyzer.append_audio(_pcm(100), is_speech=False) == EndOfTurnState.COMPLETE
            await analyzer.cleanup()

    asyncio.run(run())


def test_emotion_context_injector_tags_non_neutral_without_mutating_stored_context() -> None:
    async def run() -> None:
        injector = EmotionContextInjector(min_confidence=0.55)
        pushed: list[LLMContextFrame] = []

        async def fake_push(frame, _direction=FrameDirection.DOWNSTREAM):
            pushed.append(frame)

        injector.push_frame = fake_push  # type: ignore[method-assign]

        context = LLMContext(
            [{"role": "system", "content": "Be helpful."}, {"role": "user", "content": "This is broken again!"}]
        )
        injector.update(
            AudioDecisionUpdate(
                audio_seconds=1.0,
                latency_ms=30.0,
                finished=0.9,
                answers={"emotion": {"frustrated": 0.78, "neutral": 0.12, "happy": 0.05, "confused": 0.05}},
            )
        )
        await injector.process_frame(LLMContextFrame(context=context), FrameDirection.DOWNSTREAM)

        assert len(pushed) == 1
        assert pushed[0].context.get_messages()[-1]["content"] == "This is broken again! [Voice emotion: frustrated]"
        assert context.get_messages()[-1]["content"] == "This is broken again!"

        await injector.process_frame(LLMContextFrame(context=context), FrameDirection.DOWNSTREAM)
        assert pushed[1].context.get_messages()[-1]["content"] == "This is broken again!"

        injector.update(
            AudioDecisionUpdate(
                audio_seconds=1.0,
                latency_ms=25.0,
                finished=0.9,
                answers={"emotion": {"neutral": 0.85, "frustrated": 0.05, "happy": 0.05, "confused": 0.05}},
            )
        )
        await injector.process_frame(LLMContextFrame(context=context), FrameDirection.DOWNSTREAM)
        assert pushed[2].context.get_messages()[-1]["content"] == "This is broken again!"

    asyncio.run(run())


def test_create_audio_decision_turn_analyzer_dispatches_and_rejects_unknown():
    analyzer = create_audio_decision_turn_analyzer("dialog-dcn", base_url="http://dialog-dcn:8610")
    assert isinstance(analyzer, DialogDCNStreamTurnAnalyzer)
    try:
        create_audio_decision_turn_analyzer("unknown-backend", base_url="http://example:8610")
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError for unsupported backend")


def test_emotion_tag_filter_strips_split_and_inline_tags():
    from pipecat.frames.frames import LLMFullResponseEndFrame, LLMTextFrame

    from nemotron_voice_agent.pipecat.shared.audio_decision import EmotionTagFilter

    async def run():
        filt = EmotionTagFilter()
        pushed: list = []

        async def capture(frame, direction=FrameDirection.DOWNSTREAM):
            pushed.append(frame)

        filt.push_frame = capture

        for chunk in ["[Voice", " emotion: happy] ", "Your BMI is ", "22.86."]:
            await filt.process_frame(LLMTextFrame(text=chunk), FrameDirection.DOWNSTREAM)
        await filt.process_frame(LLMFullResponseEndFrame(), FrameDirection.DOWNSTREAM)

        texts = [f.text for f in pushed if isinstance(f, LLMTextFrame)]
        assert "".join(texts) == "Your BMI is 22.86."

        pushed.clear()
        for chunk in ["Sure! [1] ", "Here you go [Voice emotion: frustrated] now."]:
            await filt.process_frame(LLMTextFrame(text=chunk), FrameDirection.DOWNSTREAM)
        await filt.process_frame(LLMFullResponseEndFrame(), FrameDirection.DOWNSTREAM)

        texts = [f.text for f in pushed if isinstance(f, LLMTextFrame)]
        assert "".join(texts) == "Sure! [1] Here you go now."

    asyncio.run(run())


def test_emotion_tag_filter_keeps_pending_text_with_its_response():
    from pipecat.frames.frames import LLMFullResponseEndFrame, LLMTextFrame

    from nemotron_voice_agent.pipecat.runtime.gateways.realtime.protocol import REALTIME_RESPONSE_OWNER
    from nemotron_voice_agent.pipecat.shared.audio_decision import EmotionTagFilter

    async def run():
        filt = EmotionTagFilter()
        pushed = []

        async def capture(frame, direction=FrameDirection.DOWNSTREAM):
            pushed.append(frame)

        filt.push_frame = capture
        first = LLMTextFrame(text="Old line. [Voice")
        first.metadata[REALTIME_RESPONSE_OWNER] = "retired"
        first.skip_tts = True
        first.append_to_context = False
        first.includes_inter_frame_spaces = False
        await filt.process_frame(first, FrameDirection.DOWNSTREAM)

        second = LLMTextFrame(text="New line. [Voice")
        second.metadata[REALTIME_RESPONSE_OWNER] = "current"
        retired_end = LLMFullResponseEndFrame()
        retired_end.metadata[REALTIME_RESPONSE_OWNER] = "retired"
        current_end = LLMFullResponseEndFrame()
        current_end.metadata[REALTIME_RESPONSE_OWNER] = "current"
        for frame in (second, retired_end, current_end):
            await filt.process_frame(frame, FrameDirection.DOWNSTREAM)

        text_frames = [frame for frame in pushed if isinstance(frame, LLMTextFrame)]
        assert [(frame.text, frame.metadata[REALTIME_RESPONSE_OWNER]) for frame in text_frames] == [
            ("Old line. ", "retired"),
            ("New line. ", "current"),
            ("[Voice", "current"),
        ]
        rewritten = text_frames[0]
        assert rewritten.id != first.id
        assert (rewritten.skip_tts, rewritten.append_to_context, rewritten.includes_inter_frame_spaces) == (
            True,
            False,
            False,
        )
        assert pushed.index(retired_end) < pushed.index(text_frames[-1]) < pushed.index(current_end)

    asyncio.run(run())


def test_dialog_dcn_dead_stream_falls_back_when_silence_fallback_off():
    """A dropped stream must not wedge turn detection even when silence_fallback_secs is None."""

    async def run():
        analyzer = DialogDCNStreamTurnAnalyzer(
            base_url="http://127.0.0.1:1",
            silence_fallback_secs=None,
            preroll_secs=0.0,
        )
        analyzer.set_sample_rate(16000)

        # Zero preroll must not grow unboundedly during silence.
        silence_100ms = b"\x00\x00" * 1600
        analyzer.append_audio(silence_100ms, is_speech=False)
        assert len(analyzer._preroll) == 0

        # Simulate speech starting and the real _stream() failing on connect.
        def failing_connect(*_args, **_kwargs):
            raise OSError("connection refused")

        with patch(
            "nemotron_voice_agent.pipecat.shared.audio_decision.connect", side_effect=failing_connect
        ) as mock_connect:
            assert analyzer.append_audio(silence_100ms, is_speech=True) == EndOfTurnState.INCOMPLETE
            await asyncio.sleep(0.01)
            # Subsequent speech frames within the same turn must NOT storm-reconnect.
            assert analyzer.append_audio(silence_100ms, is_speech=True) == EndOfTurnState.INCOMPLETE
            assert analyzer.append_audio(silence_100ms, is_speech=True) == EndOfTurnState.INCOMPLETE
            await asyncio.sleep(0.01)
            assert mock_connect.call_count == 1

        assert analyzer._task is None
        assert analyzer._stream_failed is True

        # Silence after a dead stream must trigger the safety fallback (1000 ms).
        state = EndOfTurnState.INCOMPLETE
        for _ in range(12):
            state = analyzer.append_audio(silence_100ms, is_speech=False)
            if state == EndOfTurnState.COMPLETE:
                break
        assert state == EndOfTurnState.COMPLETE
        assert analyzer._stream_failed is False

        # clear() must also reset _ended and _stream_failed so stale state cannot leak.
        analyzer._stream_failed = True
        analyzer.clear()
        assert analyzer._ended is False
        assert analyzer._stream_failed is False
        end_state, _ = await analyzer.analyze_end_of_turn()
        assert end_state == EndOfTurnState.INCOMPLETE
        await analyzer.cleanup()

    asyncio.run(run())


def test_emotion_context_injector_skips_non_user_trailing_turn():
    """Late audio ticks must not re-tag an earlier user turn on tool-result frames."""

    async def run():
        injector = EmotionContextInjector()
        pushed: list = []

        async def capture(frame, direction=FrameDirection.DOWNSTREAM):
            pushed.append(frame)

        injector.push_frame = capture

        context = LLMContext(
            [
                {"role": "system", "content": "Be helpful."},
                {"role": "user", "content": "What is the time?"},
                {"role": "assistant", "content": ""},
                {"role": "tool", "content": '{"time": "10:00"}'},
            ]
        )
        injector.update(
            AudioDecisionUpdate(
                audio_seconds=1.0,
                latency_ms=25.0,
                finished=0.9,
                answers={"emotion": {"frustrated": 0.9, "neutral": 0.1}},
            )
        )
        await injector.process_frame(LLMContextFrame(context=context), FrameDirection.DOWNSTREAM)
        assert pushed[0].context.get_messages()[1]["content"] == "What is the time?"

    asyncio.run(run())
