"""Local-network exposure: the token gate is the only thing standing between the
LAN and a renderer, so its rules are tested directly and against a live server.
"""

import json
import os
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

from ltx25 import config, webapp
from ltx25.webapp import LOOPBACK, authorized, new_token


class TokenRule(unittest.TestCase):
    def test_no_token_configured_means_open(self):
        self.assertTrue(authorized("203.0.113.7", None, None))

    def test_loopback_is_exempt(self):
        for ip in ("127.0.0.1", "::1"):
            self.assertTrue(authorized(ip, None, "s3cr3t"), ip)

    def test_everyone_else_needs_the_token(self):
        self.assertFalse(authorized("192.168.178.44", None, "s3cr3t"))
        self.assertFalse(authorized("192.168.178.44", "", "s3cr3t"))
        self.assertFalse(authorized("192.168.178.44", "guess", "s3cr3t"))
        self.assertTrue(authorized("192.168.178.44", "s3cr3t", "s3cr3t"))

    def test_hook_can_enforce_on_loopback_too(self):
        webapp.REQUIRE_TOKEN_FOR_LOOPBACK = True
        try:
            self.assertFalse(authorized("127.0.0.1", None, "s3cr3t"))
            self.assertTrue(authorized("127.0.0.1", "s3cr3t", "s3cr3t"))
        finally:
            webapp.REQUIRE_TOKEN_FOR_LOOPBACK = False

    def test_token_shape_is_url_safe(self):
        t = new_token()
        self.assertGreaterEqual(len(t), 16)
        self.assertTrue(all(c.isalnum() or c in "-_" for c in t), t)
        self.assertNotEqual(new_token(), new_token())


class BindResolution(unittest.TestCase):
    def setUp(self):
        self.saved = {k: os.environ.get(k) for k in ("LTX25_GUI_BIND", "LTX25_GUI_TOKEN")}

    def tearDown(self):
        for k, v in self.saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def test_default_is_loopback(self):
        os.environ.pop("LTX25_GUI_BIND", None)
        self.assertEqual(config.gui_bind(), "127.0.0.1")
        self.assertFalse(config.open_bind("127.0.0.1"))

    def test_env_then_explicit_win(self):
        os.environ["LTX25_GUI_BIND"] = "0.0.0.0"
        self.assertEqual(config.gui_bind(), "0.0.0.0")
        self.assertTrue(config.open_bind(config.gui_bind()))
        self.assertEqual(config.gui_bind("127.0.0.1"), "127.0.0.1")

    def test_token_env(self):
        os.environ["LTX25_GUI_TOKEN"] = "from-env"
        self.assertEqual(config.gui_token(), "from-env")
        self.assertEqual(config.gui_token("explicit"), "explicit")
        os.environ["LTX25_GUI_TOKEN"] = "  "
        self.assertIsNone(config.gui_token())

    def test_lan_addresses_exclude_loopback(self):
        for ip in config.lan_ipv4():
            self.assertFalse(ip.startswith("127."), ip)
            self.assertIn(".", ip)


class LiveTokenServer(unittest.TestCase):
    """A real server instance on an ephemeral port, token enforced everywhere."""

    TOKEN = "test-tok3n"

    @classmethod
    def setUpClass(cls):
        webapp.Handler.host = "http://127.0.0.1:1"
        webapp.Handler.token = cls.TOKEN
        webapp.REQUIRE_TOKEN_FOR_LOOPBACK = True
        cls.httpd = ThreadingHTTPServer(("127.0.0.1", 0), webapp.Handler)
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"
        threading.Thread(target=cls.httpd.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        webapp.REQUIRE_TOKEN_FOR_LOOPBACK = False
        webapp.Handler.token = None
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def req(self, path, headers=None):
        r = urllib.request.Request(self.base + path, headers=headers or {})
        try:
            with urllib.request.urlopen(r, timeout=30) as resp:
                return resp.status, resp.read(), dict(resp.headers)
        except urllib.error.HTTPError as e:
            body, code = e.read(), e.code
            hdrs = dict(e.headers.items())
            e.close()
            return code, body, hdrs

    def test_unauthenticated_json_call_is_401(self):
        code, body, hdrs = self.req("/api/status")
        self.assertEqual(code, 401)
        self.assertIn("token", json.loads(body)["error"])
        self.assertIn("Bearer", hdrs.get("WWW-Authenticate", ""))

    def test_a_browser_gets_a_sign_in_page(self):
        code, body, _ = self.req("/", {"Accept": "text/html"})
        self.assertEqual(code, 401)
        self.assertIn(b"token required", body)
        self.assertIn(b"<form", body)

    def test_query_token_works_and_sets_a_cookie(self):
        code, body, hdrs = self.req(f"/?token={self.TOKEN}", {"Accept": "text/html"})
        self.assertEqual(code, 200)
        self.assertIn(b"local video studio", body)
        self.assertIn(f"ltx25={self.TOKEN}", hdrs.get("Set-Cookie", ""))
        # the token is injected so the page can sign its own API calls
        self.assertIn(b"window.LTX_TOKEN", body)

    def test_cookie_session_is_enough_afterwards(self):
        code, body, _ = self.req("/api/gallery", {"Cookie": f"ltx25={self.TOKEN}"})
        self.assertEqual(code, 200)
        self.assertIsInstance(json.loads(body), list)

    def test_header_token_works(self):
        code, _, _ = self.req("/api/status", {"X-Auth-Token": self.TOKEN})
        self.assertEqual(code, 200)

    def test_wrong_token_still_denied(self):
        for headers in ({"Cookie": "ltx25=nope"}, {"X-Auth-Token": "nope"},
                        {"Accept": "text/html"}):
            code, _, _ = self.req("/", headers)
            self.assertEqual(code, 401, headers)

    def test_post_is_guarded_too(self):
        code, _, _ = self.req("/api/render", {"Content-Type": "application/json"})
        self.assertEqual(code, 401)


class OpenByDefault(unittest.TestCase):
    def test_loopback_server_needs_no_token(self):
        # nothing here should require the token when running the normal way
        self.assertEqual(config.gui_bind("127.0.0.1"), "127.0.0.1")
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), webapp.Handler)
        webapp.Handler.token = None
        webapp.Handler.host = "http://127.0.0.1:1"
        port = httpd.server_address[1]
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/jobs", timeout=20) as r:
                self.assertEqual(r.status, 200)
        finally:
            httpd.shutdown()
            httpd.server_close()


if __name__ == "__main__":
    unittest.main()
