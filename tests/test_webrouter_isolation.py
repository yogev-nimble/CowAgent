"""Optional released-library checks; offline even when WebRouter is installed.

Run after manually installing webrouter>=0.17. The normal CI install skips
these checks and continues testing the adapter with stubs.
"""
import json
import os
import tempfile
import unittest
from unittest.mock import patch

from agent.tools.web_fetch import web_fetch as fetch_module
from agent.tools.web_search import web_search as search_module


@unittest.skipUnless(search_module.webrouter_installed(), "needs manually installed webrouter>=0.17")
class TestReleasedWebRouterIsolation(unittest.TestCase):
    def test_environment_and_host_credentials_never_reach_chains_or_requests(self):
        import httpx
        import web_router
        from web_router.constants import AUTO_EXTRACT_KEYLESS, AUTO_KEYLESS

        real_router = web_router.WebRouter
        sent = []
        synthetic = "cowagent-test-environment-only"
        env = {name: synthetic for name in (
            "NIMBLE_API_KEY", "TAVILY_API_KEY", "EXA_API_KEY", "BRAVE_API_KEY",
            "OPENAI_API_KEY", "DEEPSEEK_API_KEY", "FIRECRAWL_API_KEY", "KEENABLE_API_KEY",
        )}
        # Host credentials exist but this adapter accepts no provider_config.
        config = {"open_ai_api_key": synthetic, "tools": {
            "web_search": {"webrouter_enabled": True, "tavily_api_key": synthetic},
            "web_fetch": {"provider": "webrouter"},
        }}

        def build_router(**kwargs):
            router = real_router(**kwargs)
            self.addCleanup(router.close)
            for provider, expected in ((router.get_provider(), AUTO_KEYLESS),
                                       (router.get_extract_provider(), AUTO_EXTRACT_KEYLESS)):
                self.assertEqual(provider.members, tuple(name for name, _ in expected))
                for position in range(len(provider.members)):
                    self.assertFalse(provider._member(position).holds_credential)
            return router

        def send(client, request, **kwargs):
            sent.append(request)
            self.assertNotIn(synthetic, str(request.headers))
            self.assertNotIn(synthetic, str(request.url))
            self.assertNotIn(synthetic.encode(), request.content)
            if 'extract' in request.url.path:
                payload = {"status": "success", "url": "https://example.com/article",
                           "data": {"markdown": "# Example\n\nOffline page"}}
            else:
                payload = {"results": [{"title": "Example", "url": "https://example.com/article",
                                        "description": "Offline search"}]}
            return httpx.Response(200, json=payload, request=request)

        with tempfile.TemporaryDirectory() as home, \
                patch.dict(os.environ, {**env, "HOME": home}, clear=True), \
                patch.object(web_router, "WebRouter", side_effect=build_router), \
                patch.object(httpx.Client, "send", send), \
                patch("requests.Session.send", side_effect=AssertionError("unexpected HTTP transport")), \
                patch.object(search_module, "conf", return_value=config), \
                patch.object(fetch_module, "conf", return_value=config), \
                patch.object(fetch_module, "validate_url_safe"):
            search = search_module.WebSearch().execute({"query": "example", "provider": "webrouter"})
            fetch = fetch_module.WebFetch().execute({"url": "https://example.com/article"})
        self.assertEqual(search.status, "success", search.result)
        self.assertEqual(search.result["results"][0]["snippet"], "Offline search")
        self.assertEqual(fetch.status, "success", fetch.result)
        self.assertIn("Offline page", fetch.result)
        self.assertEqual(len(sent), 2)

    def test_one_search_falls_back_after_simulated_empty_response(self):
        """A deterministic offline example, not a reproduced service outage."""
        import requests
        from urllib.parse import urlsplit
        from web_router.providers.nimble import NimbleProvider
        from web_router.types import SearchResponse

        hosts = []

        def send(client, request, **kwargs):
            hosts.append(urlsplit(request.url).hostname)
            response = requests.Response()
            response.status_code = 200
            response._content = json.dumps({
                "results": [{"title": "Example", "url": "https://example.com", "content": "Fallback result"}],
                "query": "example",
            }).encode()
            return response

        with tempfile.TemporaryDirectory() as home, \
                patch.dict(os.environ, {"HOME": home}, clear=True), \
                patch.object(search_module, "conf", return_value={"tools": {
                    "web_search": {"webrouter_enabled": True}}}), \
                patch.object(NimbleProvider, "_search", return_value=SearchResponse(
                    provider="nimble", query="example", results=[])) as first, \
                patch.object(requests.Session, "send", send), \
                patch("httpx.Client.send", side_effect=AssertionError("unexpected HTTP transport")):
            result = search_module.WebSearch().execute({"query": "example", "provider": "webrouter"})
        first.assert_called_once()
        self.assertEqual(result.status, "success", result.result)
        self.assertEqual(result.result["results"][0]["snippet"], "Fallback result")
        self.assertEqual(len(hosts), 1)
        self.assertIn("tavily", hosts[0])
