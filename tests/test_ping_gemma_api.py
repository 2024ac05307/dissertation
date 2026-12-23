import io
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest.mock import Mock, patch

import ping_gemma_api


class GemmaPingTests(unittest.TestCase):
    def test_ping_defaults_to_gemini_flash_lite(self):
        response = SimpleNamespace(text="GEMMA_API_OK")
        client = SimpleNamespace(
            models=SimpleNamespace(generate_content=Mock(return_value=response))
        )

        text = ping_gemma_api.ping_model(client)

        self.assertEqual(text, "GEMMA_API_OK")
        self.assertEqual(
            client.models.generate_content.call_args.kwargs["model"],
            "gemini-3.5-flash-lite",
        )

    def test_ping_can_target_another_model(self):
        response = SimpleNamespace(text="GEMMA_API_OK")
        client = SimpleNamespace(
            models=SimpleNamespace(generate_content=Mock(return_value=response))
        )

        ping_gemma_api.ping_model(client, "gemma-4-26b-a4b-it")

        self.assertEqual(
            client.models.generate_content.call_args.kwargs["model"],
            "gemma-4-26b-a4b-it",
        )

    def test_cli_model_selection_is_used_for_ping(self):
        response = SimpleNamespace(text="GEMMA_API_OK")
        output = io.StringIO()
        with patch.object(ping_gemma_api, "load_gemini_api_key", return_value="fake-key"), patch.object(
            ping_gemma_api.genai, "Client"
        ) as client_factory, redirect_stdout(output):
            client_factory.return_value.models.generate_content.return_value = response
            result = ping_gemma_api.main(["--model", "gemma-4-26b-a4b-it"])

        self.assertEqual(result, 0)
        self.assertEqual(
            client_factory.return_value.models.generate_content.call_args.kwargs["model"],
            "gemma-4-26b-a4b-it",
        )
        self.assertIn("gemma-4-26b-a4b-it", output.getvalue())

    def test_ping_reports_http_error_without_exception_details(self):
        class ServerError(Exception):
            status_code = 503

        output = io.StringIO()
        with patch.object(ping_gemma_api, "load_gemini_api_key", return_value="fake-key"), patch.object(
            ping_gemma_api.genai, "Client"
        ) as client_factory, redirect_stdout(output):
            client_factory.return_value.models.generate_content.side_effect = ServerError(
                "details must not be printed"
            )
            result = ping_gemma_api.main([])

        self.assertEqual(result, 1)
        self.assertIn("HTTP 503", output.getvalue())
        self.assertNotIn("details must not be printed", output.getvalue())
        self.assertNotIn("fake-key", output.getvalue())

    def test_ping_skips_without_key(self):
        output = io.StringIO()
        with patch.object(ping_gemma_api, "load_gemini_api_key", return_value=None), patch.object(
            ping_gemma_api.genai, "Client"
        ) as client_factory, redirect_stdout(output):
            result = ping_gemma_api.main([])

        self.assertEqual(result, 2)
        client_factory.assert_not_called()
        self.assertIn("skipped", output.getvalue())


if __name__ == "__main__":
    unittest.main()
