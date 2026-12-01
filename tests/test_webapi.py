"""Boot the real front-end server on a random port and drive it over HTTP.

Covers routing and contracts that unit tests on helpers miss - e.g. a GET
endpoint that was only registered for POST, which came back as a JSON 404 and
silently degraded the browser UI.
"""

import json
import subprocess
import tempfile
import threading
import unittest
import urllib.error
import urllib.parse
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

from ltx25 import webapp


def multipart(fields: dict, files: dict, boundary="ltx25test"):
    body = bytearray()
    for k, v in fields.items():
        body += f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode()
    for k, (name, data) in files.items():
        body += (f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"; "
                 f"filename=\"{name}\"\r\nContent-Type: application/octet-stream\r\n\r\n").encode()
        body += data + b"\r\n"
    body += f"--{boundary}--\r\n".encode()
    return bytes(body), boundary


have_ffmpeg = subprocess.run(["which", "ffmpeg"], capture_output=True).returncode == 0


class LiveFrontEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        webapp.Handler.host = "http://127.0.0.1:1"   # nothing to proxy to in tests
        cls.httpd = ThreadingHTTPServer(("127.0.0.1", 0), webapp.Handler)
        cls.port = cls.httpd.server_address[1]
        cls.base = f"http://127.0.0.1:{cls.port}"
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    # ------------------------------------------------------------- transport
    def get(self, path):
        try:
            with urllib.request.urlopen(self.base + path, timeout=30) as r:
                return r.status, r.read()
        except urllib.error.HTTPError as e:
            body, code = e.read(), e.code
            e.close()
            return code, body

    def post(self, path, payload=None, raw=None, ctype="application/json"):
        data = raw if raw is not None else json.dumps(payload or {}).encode()
        req = urllib.request.Request(self.base + path, data=data,
                                     headers={"Content-Type": ctype}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.status, r.read()
        except urllib.error.HTTPError as e:
            body, code = e.read(), e.code
            e.close()
            return code, body

    # --------------------------------------------------------------- checks
    def test_index_is_served(self):
        status, body = self.get("/")
        self.assertEqual(status, 200)
        html = body.decode()
        self.assertIn("local video studio", html)
        for mode in ("t2v", "i2v", "flf2v", "a2v"):
            self.assertIn(f'data-mode="{mode}"', html)
        self.assertIn('id="dropA"', html)          # the audio dropzone
        self.assertIn('id="voiceSel"', html)       # the voice picker

    def test_status_reports_tts(self):
        status, body = self.get("/api/status")
        d = json.loads(body)
        self.assertEqual(status, 200)
        for key in ("url", "up", "can_start"):
            self.assertIn(key, d["tts"])

    def test_tts_endpoint_answers_get_and_post(self):
        # the browser GETs this; it used to exist only as POST and returned 404
        for path in ("/api/tts", "/api/voices"):
            status, body = self.get(path)
            d = json.loads(body)
            self.assertEqual(status, 200, path)
            self.assertNotIn("error", d, path)
            self.assertIn("up", d, path)
        status, body = self.post("/api/tts", {})
        self.assertEqual(status, 200)
        self.assertIn("up", json.loads(body))

    def test_render_rejects_bad_payloads_with_json_400(self):
        # every case here must be invalid - a valid one would start a real render
        cases = [
            {"mode": "a2v", "prompt": "a shot"},                  # no audio source
            {"mode": "a2v", "prompt": "a shot", "say": "hi",
             "audio_path": "/tmp/x.wav"},                          # both sources
            {"mode": "a2v", "prompt": "   ", "say": "hi"},         # empty prompt
            {"mode": "nonsense", "prompt": "a shot"},              # unknown mode
            {"mode": "i2v", "prompt": "a shot"},                   # needs an image
            {"mode": "flf2v", "prompt": "a shot",
             "image_path": "/tmp/a.jpg"},                          # needs a last frame
            {"mode": "a2v", "prompt": "a shot",
             "audio_path": "/nope/here.wav"},                      # file not found
        ]
        for payload in cases:
            status, body = self.post("/api/render", payload)
            self.assertEqual(status, 400, payload)
            self.assertIn("error", json.loads(body), payload)

    def test_upload_accepts_audio_and_reports_its_length(self):
        if not have_ffmpeg:
            self.skipTest("ffmpeg not installed")
        tmp = Path(tempfile.mktemp(suffix=".wav"))
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i",
                        "anullsrc=r=44100:cl=mono", "-t", "1.5", str(tmp)], check=True)
        try:
            raw, boundary = multipart({}, {"audio": ("take.wav", tmp.read_bytes())})
            status, body = self.post("/api/upload", raw=raw,
                                     ctype=f"multipart/form-data; boundary={boundary}")
            d = json.loads(body)
            self.assertEqual(status, 200, d)
            self.assertEqual(d["kind"], "audio")
            self.assertAlmostEqual(d["duration"], 1.5, places=1)
            self.assertTrue(Path(d["path"]).is_file())
            Path(d["path"]).unlink(missing_ok=True)
        finally:
            tmp.unlink(missing_ok=True)

    def test_say_endpoint_refuses_empty_text(self):
        status, body = self.post("/api/say", {"text": "   "})
        self.assertEqual(status, 400)
        self.assertIn("nothing to say", json.loads(body)["error"])

    def test_a_recording_can_be_kept_out_of_the_scratch_pile(self):
        # a take uploaded into .ltx25/uploads, then saved into recordings/
        up = Path(__file__).resolve().parents[1] / ".ltx25" / "uploads"
        up.mkdir(parents=True, exist_ok=True)
        take = up / "mic-20261201T120000.webm"
        take.write_bytes(b"\x1a\x45\xdf\xa3 fake recording bytes")
        made = []
        try:
            status, body = self.post("/api/save", {"path": str(take)})
            d = json.loads(body)
            self.assertEqual(status, 200, d)
            saved = Path(d["path"])
            made.append(saved)
            self.assertTrue(saved.is_file())
            self.assertIn("recordings", str(saved))
            self.assertIn("mic-20261201T120000", saved.name)
            self.assertEqual(saved.read_bytes(), take.read_bytes())
            # saving the same take twice must not clobber, nor crash
            status2, body2 = self.post("/api/save", {"path": str(take)})
            d2 = json.loads(body2)
            self.assertEqual(status2, 200, d2)
            made.append(Path(d2["path"]))
            self.assertNotEqual(d2["path"], str(saved))
            self.assertTrue(Path(d2["path"]).is_file())
        finally:
            take.unlink(missing_ok=True)
            for p in made:
                p.unlink(missing_ok=True)

    def test_save_refuses_anything_outside_the_scratch_dirs(self):
        for bad in ("/etc/passwd", str(Path(__file__).resolve()), "", "/tmp/nope.webm"):
            status, body = self.post("/api/save", {"path": bad})
            self.assertEqual(status, 400, bad)
            self.assertIn("only uploaded recordings", json.loads(body)["error"])

    def test_save_refuses_a_symlink_escape(self):
        up = Path(__file__).resolve().parents[1] / ".ltx25" / "uploads"
        up.mkdir(parents=True, exist_ok=True)
        link = up / "sneaky.webm"
        link.symlink_to("/etc/passwd")
        try:
            status, body = self.post("/api/save", {"path": str(link)})
            self.assertEqual(status, 400)
        finally:
            link.unlink(missing_ok=True)

    def test_media_download_param_forces_an_attachment(self):
        up = Path(__file__).resolve().parents[1] / ".ltx25" / "uploads"
        up.mkdir(parents=True, exist_ok=True)
        f = up / "take.wav"
        f.write_bytes(b"RIFF" + b"\0" * 40)
        try:
            q = urllib.parse.quote(str(f))
            try:
                with urllib.request.urlopen(f"{self.base}/media?path={q}&download=1",
                                            timeout=20) as r:
                    cd = r.headers.get("Content-Disposition", "")
            except urllib.error.HTTPError as e:
                cd = e.headers.get("Content-Disposition", "")
                e.close()
            self.assertIn("attachment", cd)
            self.assertIn("take.wav", cd)
            # the query cannot dictate the filename
            try:
                urllib.request.urlopen(f"{self.base}/media?path={q}&download=../../evil",
                                       timeout=20)
            except urllib.error.HTTPError as e:
                self.assertNotIn("evil", e.headers.get("Content-Disposition", ""))
                e.close()
        finally:
            f.unlink(missing_ok=True)
        raw, boundary = multipart({}, {"image": ("evil.exe", b"MZ\x00\x01")})
        status, body = self.post("/api/upload", raw=raw,
                                 ctype=f"multipart/form-data; boundary={boundary}")
        self.assertEqual(status, 400)
        self.assertIn("unsupported", json.loads(body)["error"])

    def test_media_route_still_blocks_traversal(self):
        status, _ = self.get("/media?path=../../etc/passwd")
        self.assertEqual(status, 404)


if __name__ == "__main__":
    unittest.main()
