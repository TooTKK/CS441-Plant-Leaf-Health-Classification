"""CPU-only regression checks for paired decisions and stateless camera requests."""
import http.client
import io
import json
import threading
import unittest
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageOps

from joint_retake import Retake, decide_view
from leaf_camera import LeafHandler, ThreadingHTTPServer


def photo(seed, mirror=False, quality=92):
    data = np.random.default_rng(seed).integers(0, 255, (24, 24, 3), dtype=np.uint8)
    image = Image.fromarray(data).resize((192, 192))
    out = io.BytesIO()
    (ImageOps.mirror(image) if mirror else image).save(out, "JPEG", quality=quality)
    return out.getvalue()


class PolicyTest(unittest.TestCase):
    def test_limits(self):
        self.assertEqual(decide_view(2., -4., 2.), (1, "first"))
        self.assertEqual(decide_view(1.9, -2., 2.), (0, "second"))
        self.assertEqual(decide_view(1.9, -1.9, 2.), (None, "unresolved"))
        self.assertEqual(decide_view(1.7, 1.299, 2.), (None, "unresolved"))
        self.assertEqual(decide_view(1.7, 1.3, 2.), (1, "agreement"))
        self.assertEqual(decide_view(-1.8, -1.3, 2.), (0, "agreement"))
        for invalid in (float("nan"), float("inf"), -1., 0.):
            with self.assertRaises(ValueError):
                decide_view(1., 1., invalid)

    def test_duplicate_and_token(self):
        policy = Retake(2.)
        original = photo(42)
        token = policy.evaluate(io.BytesIO(original), -1.7, None)["review_token"]
        for same in (original, photo(42, True), photo(42, quality=60)):
            self.assertTrue(policy.evaluate(io.BytesIO(same), -1.4, token)["repeated"])
        for wrong in (token + "f", "", "bad-token"):
            with self.assertRaises(ValueError):
                policy.evaluate(io.BytesIO(photo(3)), -1.5, wrong)
        with self.assertRaises(ValueError):
            Retake(2.).evaluate(io.BytesIO(photo(3)), -1.4, token)

    def test_http(self):
        def predict(_):
            return [dict(prediction="visible_disease", margin=1.6, suggest_retake=True)]
        with ThreadingHTTPServer(("127.0.0.1", 0), LeafHandler) as server:
            server.screen = SimpleNamespace(predict=predict, fusion=True)
            server.inference_lock = threading.Lock()
            server.retake = Retake(2.)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()

            def post(data, status=200, token=None):
                headers = {"Content-Type": "image/jpeg"}
                if token is not None:
                    headers["X-Leaf-Review"] = token
                client = http.client.HTTPConnection(*server.server_address, timeout=5)
                try:
                    client.request("POST", "/predict", data, headers)
                    response = client.getresponse()
                    self.assertEqual(response.status, status)
                    return json.loads(response.read())
                finally:
                    client.close()

            try:
                first = post(photo(43))
                self.assertTrue(first["suggest_retake"])
                token = first["review_token"]
                post(photo(43, True), 400, token)
                post(photo(44), 400, "bad")
                post(b"bad-image", 400)
                second = post(photo(44), token=token)
                self.assertTrue(second["agreement"])
                self.assertFalse(second["suggest_retake"])
                self.assertEqual(second["prediction"], "visible_disease")
                server.retake = None
                legacy = post(photo(44))
                self.assertTrue(legacy["suggest_retake"])
                self.assertNotIn("review_token", legacy)
            finally:
                server.shutdown()
                thread.join(timeout=5)


if __name__ == "__main__":
    unittest.main()
