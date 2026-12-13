"""Serve the leaf photo checker locally. Use --host 0.0.0.0 to accept LAN clients."""

import argparse
import io
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import torch
from PIL import Image

from predict_photo_health import PhotoHealth, default_model_dir


HERE = Path(__file__).resolve().parent
MAX_BYTES = 20 * 1024 * 1024


class LeafHandler(BaseHTTPRequestHandler):
    def send_body(self, status, mime, data):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(data)

    def reply(self, status, **values):
        self.send_body(status, "application/json", json.dumps(values).encode())

    def do_GET(self):
        if self.path == "/":
            page = (HERE / "leaf_camera.html").read_text(encoding="utf-8")
            if self.server.screen.fusion or self.server.retake:
                mode = "Two-view review" if self.server.retake else "Local feature fusion"
                page = page.replace("<!--mode-->", " · " + mode)
            if self.server.report:
                link = '<a class="report" href="/report" target="_blank" rel="noopener">Review the 66-photo evaluation</a>'
                page = page.replace("<!--report-->", link)
            self.send_body(200, "text/html; charset=utf-8", page.encode("utf-8"))
        elif self.path == "/report" and self.server.report:
            self.send_body(200, "text/html; charset=utf-8", self.server.report.read_bytes())
        elif self.path == "/example.jpg" and self.server.example.is_file():
            self.send_body(200, "image/jpeg", self.server.example.read_bytes())
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path != "/predict":
            self.send_error(404)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        if not 0 < length <= MAX_BYTES:
            self.reply(413, error="Choose a photo up to 20 MB.")
            return
        if self.headers.get_content_type() not in ("image/jpeg", "image/png", "image/webp"):
            self.reply(415, error="Choose a JPEG, PNG or WebP photo.")
            return
        self.connection.settimeout(30)
        try:
            with io.BytesIO(self.rfile.read(length)) as photo:
                with Image.open(photo) as im:
                    if im.width * im.height > 50_000_000:
                        self.reply(413, error="Resize the image to 50 megapixels or less.")
                        return
                photo.seek(0)
                with self.server.inference_lock:
                    prediction = self.server.screen.predict([photo])[0]
                extra = {}
                if self.server.retake:
                    photo.seek(0)
                    try:
                        extra = self.server.retake.evaluate(photo, prediction["margin"],
                                                            self.headers.get("X-Leaf-Review"))
                    except ValueError:
                        self.reply(400, error="The previous check expired. Clear both photos and try again.")
                        return
                    if extra.get("repeated"):
                        self.reply(400, error="These views look too similar. Move closer and change the angle.")
                        return
        except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
            self.reply(400, error="Could not open this file. Try another clear leaf photo.")
            return
        self.reply(200, prediction=prediction["prediction"],
                   suggest_retake=prediction["suggest_retake"] and not extra.get("agreement", False),
                   focus=prediction.get("focus"), **extra)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=default_model_dir())
    parser.add_argument("--fusion", action="store_true", help="Use experimental local plus whole-image scoring")
    parser.add_argument("--joint-retake", action="store_true", help="Check agreement of two distinct views")
    parser.add_argument("--report", type=Path, help="Optional standalone evaluation HTML to serve at /report")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8441)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    if args.report and not args.report.is_file():
        parser.error("Expected an existing report file")
    torch.set_num_threads(4)
    config = json.loads((args.model_dir / "model.json").read_text(encoding="utf-8"))
    if config.get("detail_head") and args.fusion:
        parser.error("Detail models include the selected scoring rule. Omit --fusion.")
    if args.joint_retake and not (config.get("detail_head") or args.fusion):
        parser.error("--joint-retake requires the detail model or the spot model with --fusion")
    screen = PhotoHealth(args.model_dir, args.device, fusion=args.fusion)
    with ThreadingHTTPServer((args.host, args.port), LeafHandler) as server:
        server.screen = screen
        server.retake = None
        if args.joint_retake:
            from joint_retake import Retake
            server.retake = Retake(screen.review_below)
        server.report = args.report
        server.inference_lock = threading.Lock()
        server.example = args.model_dir / "example.jpg"
        if not server.example.exists():
            server.example = HERE.parent / "data/photo_health_confirmation/inat_83259514.jpg"
        print(f"Open http://{args.host}:{server.server_port}/ and press Ctrl+C to stop the server.", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
