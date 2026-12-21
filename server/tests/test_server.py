"""python -m unittest discover -s tests  (server 폴더에서)"""
from __future__ import annotations

import base64
import json
import threading
import unittest
import urllib.request
from urllib.error import HTTPError

import numpy as np

from snapguard_server.app import serve
from snapguard_server.dummy import DummyEngine

PORT = 18765


def tick(t: float, loud: bool = False) -> dict:
    sr = 22050
    rng = np.random.default_rng(int(t * 2))
    a = (rng.standard_normal(sr // 2) * (0.5 if loud else 0.01)).clip(-1, 1).astype("<f4")
    f = np.full((180, 320, 4), 128, np.uint8)
    return {
        "t": t,
        "sample_rate": sr,
        "audio": base64.b64encode(a.tobytes()).decode(),
        "frame": {"width": 320, "height": 180, "format": "rgba", "time": t + 0.2, "data": base64.b64encode(f.tobytes()).decode()},
    }


class ServerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.httpd = serve(DummyEngine(), PORT)
        threading.Thread(target=cls.httpd.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def req(self, path: str, body=None, headers=None):
        h = {"Origin": "chrome-extension://abc"}
        h.update(headers or {})
        data = None if body is None else json.dumps(body).encode()
        r = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=data, headers=h, method="POST" if data else "GET")
        try:
            with urllib.request.urlopen(r) as res:
                return res.status, json.loads(res.read())
        except HTTPError as e:
            return e.code, json.loads(e.read())

    def test_health(self):
        code, j = self.req("/v1/health")
        self.assertEqual(code, 200)
        self.assertEqual(j["engine"], "dummy-loudness")
        self.assertEqual(j["lookahead_ticks"], 2)

    def test_web_origin_rejected(self):
        code, j = self.req("/v1/health", headers={"Origin": "https://evil.example"})
        self.assertEqual(code, 403)
        code, _ = self.req("/v1/ticks", {"session": "x", "ticks": []}, headers={"Origin": "https://evil.example"})
        self.assertEqual(code, 403)

    def test_bad_host_rejected(self):
        code, _ = self.req("/v1/health", headers={"Host": "attacker.example:18765"})
        self.assertEqual(code, 403)

    def test_scores_delayed_by_lookahead_and_spike(self):
        scores = []
        for k in range(20):
            code, j = self.req("/v1/ticks", {"session": "s1", "video_id": "v", "duration": 100, "ticks": [tick(k * 0.5, loud=(k == 14))]})
            self.assertEqual(code, 200, j)
            scores += j["scores"]
        self.assertEqual([s["t"] for s in scores], [k * 0.5 for k in range(18)])  # 마지막 2틱은 아직 미확정
        by_t = {s["t"]: s["score"] for s in scores}
        self.assertGreater(by_t[7.0], 0.9)   # 큰 소리 틱
        self.assertGreater(by_t[6.0], 0.9)   # 미래 2틱 안에 큰 소리가 보임
        self.assertLess(by_t[3.0], 0.1)

    def test_resend_and_gap(self):
        self.req("/v1/ticks", {"session": "s2", "ticks": [tick(0), tick(0.5), tick(1.0)]})
        code, j = self.req("/v1/ticks", {"session": "s2", "ticks": [tick(1.0), tick(1.5)]})  # 1.0은 재전송 → 무시
        self.assertEqual([s["t"] for s in j["scores"]], [0.5])
        self.assertFalse(j["restarted"])
        code, j = self.req("/v1/ticks", {"session": "s2", "ticks": [tick(5.0)]})  # 틱이 빠짐 → 새 세션
        self.assertTrue(j["restarted"])

    def test_bad_frame_size(self):
        t = tick(0)
        t["frame"]["width"] = 100
        code, j = self.req("/v1/ticks", {"session": "s3", "ticks": [t]})
        self.assertEqual(code, 400)


if __name__ == "__main__":
    unittest.main()
