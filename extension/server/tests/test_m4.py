"""M4 엔진 동작 확인 (번들이 있을 때만). 가짜 소리·프레임 → 점수가 17틱 늦게, 0~1 사이로 나오는지.
확장은 영상 중간부터 세션을 시작하므로 t=2.5 부터 보낸다 (0초 시작만 가정한 버그가 있었음).

  cd server && SNAPGUARD_M4_FOLDS=0 .venv/bin/python -m unittest tests.test_m4 -v
"""
import os
import unittest
from pathlib import Path

import numpy as np

BUNDLE = Path(os.environ.get("SNAPGUARD_M4_BUNDLE", Path(__file__).resolve().parent.parent / "bundle"))


@unittest.skipUnless((BUNDLE / "src" / "train_m4_ensemble.py").exists(), "M4 번들 없음")
class M4EngineTest(unittest.TestCase):
    def test_scores_after_lookahead(self):
        import snapguard_m4  # noqa: F401  lightgbm 먼저
        from snapguard_m4.engine import LOOKAHEAD, M4Engine
        from snapguard_server.engine import SessionInfo, Tick

        os.environ.setdefault("SNAPGUARD_M4_FOLDS", "0")
        eng = M4Engine()
        s = eng.new_session(SessionInfo("test", 60.0))
        rng = np.random.default_rng(0)
        got = []
        for i in range(LOOKAHEAD + 10):
            a = (rng.standard_normal(11025) * 0.05).astype(np.float32)
            f = (rng.random((134, 320, 3)) * 255).astype(np.uint8)
            t = 2.5 + i * 0.5
            out = s.push(Tick(t=t, audio=a, sample_rate=22050, frame=f, frame_time=t))
            if i < LOOKAHEAD:
                self.assertEqual(out, [])
            got += out
        self.assertEqual([x.t for x in got], [2.5 + i * 0.5 for i in range(10)])
        self.assertTrue(all(0.0 <= x.score <= 1.0 for x in got))


if __name__ == "__main__":
    unittest.main()
