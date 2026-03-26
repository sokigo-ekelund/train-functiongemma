#!/usr/bin/env python3
"""Unit tests for demo_email.py"""

import io
import json
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Thread
from unittest.mock import patch

import demo_email
from demo_email import (
    call_ollama,
    parse_function_call,
    print_email_preview,
    print_generic_call,
    main,
)


# ---------------------------------------------------------------------------
# parse_function_call
# ---------------------------------------------------------------------------

class TestParseFunctionCall(unittest.TestCase):

    def test_send_email_standard(self):
        raw = (
            "<start_function_call>call:send_email{"
            "recipient:<escape>anna@example.com<escape>,"
            "subject:<escape>Meeting<escape>,"
            "body:<escape>Hi Anna!<escape>}"
            "<end_function_call>"
        )
        result = parse_function_call(raw)
        self.assertIsNotNone(result)
        name, params = result
        self.assertEqual(name, "send_email")
        self.assertEqual(params["recipient"], "anna@example.com")
        self.assertEqual(params["subject"], "Meeting")
        self.assertEqual(params["body"], "Hi Anna!")

    def test_call_ai_api(self):
        raw = (
            "<start_function_call>call:call_ai_api{"
            "prompt:<escape>Write a poem<escape>,"
            "model:<escape>gpt-4<escape>}"
            "<end_function_call>"
        )
        name, params = parse_function_call(raw)
        self.assertEqual(name, "call_ai_api")
        self.assertEqual(params["prompt"], "Write a poem")
        self.assertEqual(params["model"], "gpt-4")

    def test_chain_ai_then_email(self):
        raw = (
            "<start_function_call>call:chain_ai_then_email{"
            "ai_prompt:<escape>Write a report<escape>,"
            "ai_model:<escape>claude-3<escape>,"
            "email_recipient:<escape>erik@test.se<escape>,"
            "email_subject:<escape>Report<escape>}"
            "<end_function_call>"
        )
        name, params = parse_function_call(raw)
        self.assertEqual(name, "chain_ai_then_email")
        self.assertEqual(len(params), 4)
        self.assertEqual(params["email_recipient"], "erik@test.se")

    def test_no_function_call_plain_text(self):
        self.assertIsNone(parse_function_call("Just some plain text"))

    def test_no_function_call_empty_string(self):
        self.assertIsNone(parse_function_call(""))

    def test_malformed_missing_call_prefix(self):
        raw = "<start_function_call>send_email{body:<escape>hi<escape>}<end_function_call>"
        self.assertIsNone(parse_function_call(raw))

    def test_no_params_extracted_when_escape_missing(self):
        raw = "<start_function_call>call:send_email{recipient:anna@example.com}<end_function_call>"
        name, params = parse_function_call(raw)
        self.assertEqual(name, "send_email")
        self.assertEqual(params, {})

    def test_multiline_body(self):
        raw = (
            "<start_function_call>call:send_email{"
            "recipient:<escape>a@b.com<escape>,"
            "subject:<escape>Hi<escape>,"
            "body:<escape>Line one\nLine two<escape>}"
            "<end_function_call>"
        )
        name, params = parse_function_call(raw)
        self.assertEqual(name, "send_email")
        self.assertIn("\n", params["body"])

    def test_empty_param_value(self):
        raw = (
            "<start_function_call>call:send_email{"
            "recipient:<escape><escape>,"
            "subject:<escape>Hi<escape>,"
            "body:<escape>text<escape>}"
            "<end_function_call>"
        )
        name, params = parse_function_call(raw)
        self.assertEqual(params["recipient"], "")

    def test_without_end_function_call_tag(self):
        """Model output may omit the closing tag (Ollama stops at the stop token)."""
        raw = (
            "<start_function_call>call:send_email{"
            "recipient:<escape>x@y.com<escape>,"
            "subject:<escape>Test<escape>,"
            "body:<escape>Body<escape>}"
        )
        name, params = parse_function_call(raw)
        self.assertEqual(name, "send_email")
        self.assertEqual(params["recipient"], "x@y.com")

    def test_special_characters_in_values(self):
        raw = (
            "<start_function_call>call:send_email{"
            "recipient:<escape>user+tag@example.com<escape>,"
            "subject:<escape>Pris: 100 kr & moms<escape>,"
            "body:<escape>Hej! Är du med?<escape>}"
            "<end_function_call>"
        )
        name, params = parse_function_call(raw)
        self.assertEqual(params["recipient"], "user+tag@example.com")
        self.assertIn("&", params["subject"])
        self.assertIn("?", params["body"])

    def test_swedish_characters(self):
        raw = (
            "<start_function_call>call:send_email{"
            "recipient:<escape>åsa@örebro.se<escape>,"
            "subject:<escape>Möte imorgon<escape>,"
            "body:<escape>Hej Åsa, mötet är kl 10.<escape>}"
            "<end_function_call>"
        )
        name, params = parse_function_call(raw)
        self.assertEqual(params["recipient"], "åsa@örebro.se")
        self.assertIn("Åsa", params["body"])


# ---------------------------------------------------------------------------
# print_email_preview
# ---------------------------------------------------------------------------

class TestPrintEmailPreview(unittest.TestCase):

    def _capture(self, params: dict) -> str:
        buf = io.StringIO()
        with patch("sys.stdout", buf):
            print_email_preview(params)
        return buf.getvalue()

    def test_output_contains_recipient_and_subject(self):
        output = self._capture({
            "recipient": "anna@example.com",
            "subject": "Meeting",
            "body": "Hello!",
        })
        self.assertIn("anna@example.com", output)
        self.assertIn("Meeting", output)
        self.assertIn("Hello!", output)

    def test_fallback_to_key(self):
        """The 'to' key should work as fallback for 'recipient'."""
        output = self._capture({
            "to": "fallback@test.com",
            "subject": "Test",
            "body": "Body",
        })
        self.assertIn("fallback@test.com", output)

    def test_missing_fields_show_placeholder(self):
        output = self._capture({})
        self.assertIn("???", output)

    def test_box_lines_equal_width(self):
        output = self._capture({
            "recipient": "a@b.com",
            "subject": "S",
            "body": "B",
        })
        lines = [l for l in output.splitlines() if "║" in l or "╔" in l or "╚" in l]
        widths = {len(l) for l in lines}
        self.assertEqual(len(widths), 1, f"Uneven box widths: {widths}")

    def test_long_body_wraps(self):
        long_body = "word " * 50
        output = self._capture({
            "recipient": "a@b.com",
            "subject": "S",
            "body": long_body.strip(),
        })
        body_lines = [l for l in output.splitlines() if "║" in l and "To:" not in l
                      and "Subject:" not in l and "EMAIL" not in l and "═" not in l]
        self.assertGreater(len(body_lines), 1)


# ---------------------------------------------------------------------------
# print_generic_call
# ---------------------------------------------------------------------------

class TestPrintGenericCall(unittest.TestCase):

    def test_output_contains_function_name_and_params(self):
        buf = io.StringIO()
        with patch("sys.stdout", buf):
            print_generic_call("call_ai_api", {"prompt": "Hello", "model": "gpt-4"})
        output = buf.getvalue()
        self.assertIn("call_ai_api", output)
        self.assertIn("prompt: Hello", output)
        self.assertIn("model: gpt-4", output)

    def test_empty_params(self):
        buf = io.StringIO()
        with patch("sys.stdout", buf):
            print_generic_call("some_func", {})
        output = buf.getvalue()
        self.assertIn("some_func", output)


# ---------------------------------------------------------------------------
# call_ollama – network error handling
# ---------------------------------------------------------------------------

class TestCallOllamaErrors(unittest.TestCase):

    def test_connection_refused_exits(self):
        """Calling a port where nothing listens should sys.exit with a message."""
        original_url = demo_email.OLLAMA_URL
        demo_email.OLLAMA_URL = "http://localhost:19999/api/generate"
        try:
            with self.assertRaises(SystemExit) as ctx:
                call_ollama("test")
            self.assertIn("Could not connect", str(ctx.exception))
        finally:
            demo_email.OLLAMA_URL = original_url

    def test_empty_response_field(self):
        """If the API returns JSON without 'response', we get an empty string."""
        handler_cls = _make_handler(200, {"model": "test"})
        server, port = _start_server(handler_cls)
        original_url = demo_email.OLLAMA_URL
        demo_email.OLLAMA_URL = f"http://localhost:{port}/api/generate"
        try:
            result = call_ollama("test")
            self.assertEqual(result, "")
        finally:
            demo_email.OLLAMA_URL = original_url
            server.shutdown()

    def test_valid_response(self):
        raw = "<start_function_call>call:send_email{recipient:<escape>a@b.com<escape>}<end_function_call>"
        handler_cls = _make_handler(200, {"response": raw})
        server, port = _start_server(handler_cls)
        original_url = demo_email.OLLAMA_URL
        demo_email.OLLAMA_URL = f"http://localhost:{port}/api/generate"
        try:
            result = call_ollama("test")
            self.assertEqual(result, raw)
        finally:
            demo_email.OLLAMA_URL = original_url
            server.shutdown()


# ---------------------------------------------------------------------------
# main – integration
# ---------------------------------------------------------------------------

class TestMain(unittest.TestCase):

    def test_main_send_email(self):
        raw = (
            "<start_function_call>call:send_email{"
            "recipient:<escape>anna@example.com<escape>,"
            "subject:<escape>Hi<escape>,"
            "body:<escape>Hello!<escape>}"
            "<end_function_call>"
        )
        with patch.object(demo_email, "call_ollama", return_value=raw), \
             patch("sys.argv", ["demo_email.py"]), \
             patch("sys.stdout", io.StringIO()) as buf:
            main()
        output = buf.getvalue()
        self.assertIn("EMAIL PREVIEW", output)
        self.assertIn("anna@example.com", output)

    def test_main_non_email_function(self):
        raw = (
            "<start_function_call>call:call_ai_api{"
            "prompt:<escape>hi<escape>,"
            "model:<escape>gpt-4<escape>}"
            "<end_function_call>"
        )
        with patch.object(demo_email, "call_ollama", return_value=raw), \
             patch("sys.argv", ["demo_email.py"]), \
             patch("sys.stdout", io.StringIO()) as buf:
            main()
        output = buf.getvalue()
        self.assertIn("Function: call_ai_api", output)

    def test_main_no_function_call(self):
        with patch.object(demo_email, "call_ollama", return_value="plain text"), \
             patch("sys.argv", ["demo_email.py"]), \
             patch("sys.stdout", io.StringIO()) as buf:
            main()
        output = buf.getvalue()
        self.assertIn("No function call detected", output)

    def test_main_custom_prompt(self):
        raw = (
            "<start_function_call>call:send_email{"
            "recipient:<escape>x@y.com<escape>,"
            "subject:<escape>S<escape>,"
            "body:<escape>B<escape>}"
            "<end_function_call>"
        )
        with patch.object(demo_email, "call_ollama", return_value=raw) as mock_ollama, \
             patch("sys.argv", ["demo_email.py", "custom prompt"]), \
             patch("sys.stdout", io.StringIO()):
            main()
        mock_ollama.assert_called_once_with("custom prompt")

    def test_main_ollama_down(self):
        original_url = demo_email.OLLAMA_URL
        demo_email.OLLAMA_URL = "http://localhost:19999/api/generate"
        try:
            with patch("sys.argv", ["demo_email.py"]), \
                 patch("sys.stdout", io.StringIO()), \
                 self.assertRaises(SystemExit) as ctx:
                main()
            self.assertIn("Could not connect", str(ctx.exception))
        finally:
            demo_email.OLLAMA_URL = original_url


# ---------------------------------------------------------------------------
# Helpers: tiny HTTP server for mocking Ollama
# ---------------------------------------------------------------------------

def _make_handler(status: int, body: dict):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(body).encode())

        def log_message(self, *args):
            pass
    return Handler


def _start_server(handler_cls) -> tuple[HTTPServer, int]:
    server = HTTPServer(("127.0.0.1", 0), handler_cls)
    port = server.server_address[1]
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, port


if __name__ == "__main__":
    unittest.main()
