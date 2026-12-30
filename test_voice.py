"""Offline handler tests. No provider SDK, requests or credentials required."""
import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase, main
from unittest.mock import AsyncMock, MagicMock, patch


class HttpError(Exception):
    def __init__(self, status_code, detail, headers=None):
        self.status_code, self.detail, self.headers = status_code, detail, headers


class HandlerTests(IsolatedAsyncioTestCase):
    def setUp(self):
        # Stub third-party boundaries. Exercise the actual async handlers.
        web = MagicMock()
        web.FastAPI.return_value.post.side_effect = lambda _: lambda fn: fn
        web.FastAPI.return_value.get.side_effect = lambda _: lambda fn: fn
        web.HTTPException = HttpError
        web.Form.side_effect = lambda default: default
        providers = {k: MagicMock() for k in (
            "fastapi.middleware", "fastapi.middleware.cors", "edge_tts", "groq")}
        providers.update({
            "fastapi": web,
            "fastapi.responses": SimpleNamespace(StreamingResponse=lambda body, **kw: body),
            "pydantic": SimpleNamespace(BaseModel=object),
        })
        spec = importlib.util.spec_from_file_location("voice_service", Path(__file__).with_name("main.py"))
        self.api = importlib.util.module_from_spec(spec)
        with patch.dict("sys.modules", providers), patch.dict(os.environ, APP_API_KEY="fixture"):
            spec.loader.exec_module(self.api)
        self.create = self.api.groq_client.audio.transcriptions.create
        self.api.groq_client.audio.transcriptions.with_raw_response = None
        self.create.return_value = SimpleNamespace(text="नमस्ते World")
        self.file = SimpleNamespace(filename="voice.mp3", read=AsyncMock(return_value=b"fixed"))
        self.response = SimpleNamespace(headers={})

    async def test_original_file_only_request(self):
        result = await self.api.speech_to_text(self.response, self.file, "fixture")
        self.assertEqual(result, {"text": "नमस्ते World"})
        self.create.assert_called_once_with(file=("voice.mp3", b"fixed"), model="whisper-large-v3-turbo")
        self.assertEqual(self.response.headers["X-Voice-Language"], "auto")

    async def test_language_options(self):
        for language in ("hi", "en", "hinglish", "multilingual"):
            await self.api.speech_to_text(self.response, self.file, "fixture", language)
            options = self.create.call_args.kwargs
            self.assertEqual(options.get("language"), {"hi": "hi", "en": "en", "hinglish": "hi"}.get(language))
            self.assertEqual("prompt" in options, language in ("hinglish", "multilingual"))
            self.assertEqual(self.response.headers["X-Voice-Language"], language)

    async def test_desktop_context_is_opt_in_and_server_owned(self):
        for mode in ("desktop", "desktop-hi"):
            await self.api.speech_to_text(self.response, self.file, "fixture", mode)
            options = self.create.call_args.kwargs
            self.assertEqual(options["prompt"], self.api.DESKTOP_CONTEXT)
            self.assertEqual(options.get("language"), "hi" if mode == "desktop-hi" else None)
            self.assertEqual(self.response.headers["X-Voice-Language"], mode)
            self.assertEqual(options["model"], "whisper-large-v3-turbo")
        self.assertEqual(self.api.speech_options("auto"), {})
        self.assertNotEqual(self.api.DESKTOP_CONTEXT, self.api.MIXED_CONTEXT)

    async def test_missing_config_or_key_and_invalid_language_never_reach_provider(self):
        for key, mode, code in ((None, "auto", 401), ("wrong", "auto", 401),
                                ("fixture", "unknown", 422), ("fixture", "auto", 503)):
            if code == 503:
                self.api.APP_API_KEY = ""
            with self.assertRaises(HttpError) as caught:
                await self.api.speech_to_text(self.response, self.file, key, mode)
            self.assertEqual(caught.exception.status_code, code)
        self.file.read.assert_not_called()
        self.create.assert_not_called()
        with self.assertRaises(HttpError):
            await self.api.text_to_speech(None, "fixture")
        self.api.edge_tts.Communicate.assert_not_called()

    async def test_empty_audio(self):
        self.file.read.return_value = b""
        with self.assertRaises(HttpError) as caught:
            await self.api.speech_to_text(self.response, self.file, "fixture")
        self.assertEqual(caught.exception.status_code, 422)
        self.create.assert_not_called()

    async def test_errors_do_not_expose_provider_responses(self):
        limited = RuntimeError("internal detail")
        limited.status_code = 429
        limited.response = SimpleNamespace(headers={"retry-after": "9"})
        for error, code in ((TimeoutError(), 504), (RuntimeError("internal detail"), 502), (limited, 429)):
            self.create.side_effect = error
            with self.assertRaises(HttpError) as caught:
                await self.api.speech_to_text(self.response, self.file, "fixture")
            self.assertEqual(caught.exception.status_code, code)
            self.assertNotIn("internal detail", caught.exception.detail)
            if code == 429:
                self.assertEqual(caught.exception.headers["Retry-After"], "9")

    async def test_model_selection_and_remaining_header_allowlist(self):
        raw = MagicMock()
        self.api.groq_client.audio.transcriptions.with_raw_response = raw
        raw.create.return_value.parse.return_value = self.create.return_value
        for mode, quota in (("accurate", "12"), ("accurate-hi", "0"), ("auto", "not numeric")):
            self.response.headers.clear()
            raw.create.return_value.headers = {"x-ratelimit-remaining-requests": quota, "secret": "private"}
            result = await self.api.speech_to_text(self.response, self.file, "fixture", mode)
            self.assertEqual(result, {"text": "नमस्ते World"})
            options = raw.create.call_args.kwargs
            self.assertEqual(options["model"], self.api.TURBO if mode == "auto" else self.api.ACCURATE)
            self.assertEqual(options.get("language"), "hi" if mode == "accurate-hi" else None)
            self.assertEqual(self.response.headers.get("X-Voice-Remaining"), quota if quota.isdigit() else None)
            self.assertNotIn("secret", self.response.headers)
        self.create.assert_not_called()

    async def test_code_switch_context_is_limited_to_hindi_accuracy_mode(self):
        base = self.api.speech_options("accurate")
        hindi = self.api.speech_options("accurate-hi")
        self.assertIn("लिए a ", hindi["prompt"])
        self.assertNotIn("लिए a ", base["prompt"])
        self.assertEqual(self.api.speech_options("accurate"), base)
        self.assertEqual(self.api.speech_options("auto"), {})
        self.create.return_value = SimpleNamespace(text="यह मेरा linear algebra का lesson है")
        result = await self.api.speech_to_text(self.response, self.file, "fixture", "accurate-hi")
        self.assertEqual(result["text"], self.create.return_value.text)
        self.create.assert_called_once()

    async def test_shared_cooldown_no_automatic_replay_and_recovery(self):
        limited = RuntimeError("private")
        limited.status_code = 429
        limited.response = SimpleNamespace(headers={"retry-after": "863.2"})
        self.create.side_effect = [limited, self.create.return_value]
        with patch.object(self.api, "time", SimpleNamespace(monotonic=MagicMock(return_value=100))) as clock:
            for now, mode, wait in [(100, "desktop-hi", "864"), (963, "auto", "1")]:
                clock.monotonic.return_value = now
                with self.assertRaises(HttpError) as caught:
                    await self.api.speech_to_text(self.response, self.file, "fixture", mode)
                self.assertEqual(caught.exception.status_code, 429)
                self.assertEqual(caught.exception.headers["Retry-After"], wait)
                self.assertEqual(self.create.call_count, 1)
                self.assertEqual(self.file.read.await_count, 1)
            clock.monotonic.return_value = 964
            await self.api.speech_to_text(self.response, self.file, "fixture")
            self.assertEqual(self.create.call_count, 2)
        for bad in ["-1", "not a number", None, "inf", "nan", "1e10"]:
            self.assertIsNone(self.api.seconds_until_retry(bad))

    async def test_tts_plays_first_chunk_once_and_preserves_stream(self):
        async def chunks():
            yield {"type": "metadata"}
            for b in (b"", b"first", b"second"):
                yield {"type": "audio", "data": b}
        self.api.edge_tts.Communicate.return_value.stream = chunks
        stream = await self.api.text_to_speech(SimpleNamespace(text="test", voice="demo"), "fixture")
        self.assertEqual([b async for b in stream], [b"first", b"second"])

    async def test_tts_rejects_empty_audio_before_start(self):
        async def chunks():
            yield {"type": "metadata"}
        self.api.edge_tts.Communicate.return_value.stream = chunks
        with self.assertRaises(HttpError) as caught:
            await self.api.text_to_speech(SimpleNamespace(text="test", voice="demo"), "fixture")
        self.assertEqual(caught.exception.status_code, 502)


if __name__ == "__main__":
    main()
