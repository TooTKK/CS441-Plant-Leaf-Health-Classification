"""Stateless single-retake policy shared by the local camera and paired evaluation."""
import hashlib
import hmac
import math
import secrets

import numpy as np
from PIL import Image, ImageOps


def decide_view(first, second, cutoff):
    """Return the binary call, if available, and the evidence used to reach it."""
    if not all(math.isfinite(s) for s in (first, second, cutoff)) or cutoff <= 0:
        raise ValueError("Invalid review score")
    if abs(first) >= cutoff:
        return int(first > 0), "first"
    if abs(second) >= cutoff:
        return int(second > 0), "second"
    if first * second > 0 and abs(first + second) >= 1.5 * cutoff:
        return int(first > 0), "agreement"
    return None, "unresolved"


def fingerprints(source):
    # Match the development dHash, also checking a left/right mirror on the retake.
    with Image.open(source) as photo:
        small = np.array(ImageOps.exif_transpose(photo).convert("L").resize((9, 8), Image.Resampling.LANCZOS))
    return tuple(int.from_bytes(np.packbits(v[:, 1:] > v[:, :-1]).tobytes(), "big")
                 for v in (small, small[:, ::-1]))


def repeated(first, second):
    return any(bin(first ^ value).count("1") <= 5 for value in second)


class Retake:
    """Only the browser holds the signed first-view score and fingerprint."""
    def __init__(self, cutoff):
        self.cutoff = cutoff
        self.key = secrets.token_bytes(32)

    def sign(self, data):
        return hmac.new(self.key, data.encode("ascii"), hashlib.sha256).hexdigest()

    def evaluate(self, photo, score, token):
        if token is None:
            if abs(score) >= self.cutoff:
                return {}
            digest, _ = fingerprints(photo)
            data = float(score).hex() + "," + format(digest, "016x")
            return {"review_token": data + "," + self.sign(data)}
        if len(token) > 160 or not token.isascii():
            raise ValueError("Invalid token")
        data, signature = token.rsplit(",", 1)
        if not hmac.compare_digest(self.sign(data), signature):
            raise ValueError("Invalid token")
        margin, original = data.split(",")
        if repeated(int(original, 16), fingerprints(photo)):
            return {"repeated": True}
        _, basis = decide_view(float.fromhex(margin), score, self.cutoff)
        return {"agreement": basis == "agreement"}
