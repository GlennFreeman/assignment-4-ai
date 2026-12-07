"""Run with: uv run python -m unittest discover tests"""

import struct
import sys
import unittest
import zlib
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

from PIL import Image

sys.path.insert(0, str(Path(__file__).parent.parent))

import app as service
from images import read_image
from train import build_model


def photo(format="JPEG", size=(300, 200), mode="RGB", **options):
    buffer = BytesIO()
    Image.new(mode, size).save(buffer, format, **options)
    return buffer.getvalue()


def png_bomb(width, height):
    """A tiny PNG whose header claims enormous dimensions."""
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(b"\0" * 999)) + chunk(b"IEND", b"")


class ClassifyTests(unittest.TestCase):
    def setUp(self):
        # Untrained weights: these tests cover input handling, not accuracy.
        patcher = patch.object(service, "model", build_model())
        patcher.start()
        self.addCleanup(patcher.stop)
        self.client = service.app.test_client()

    def send(self, data, name="photo.jpg"):
        return self.client.post("/classify", data={"image": (BytesIO(data), name)})

    def assert_refused(self, response, status, text):
        self.assertEqual(response.status_code, status)
        self.assertIn(text, response.json["error"])

    def test_accepts_supported_images(self):
        exif = Image.Exif()
        exif[0x0112] = 6  # rotated phone photo
        samples = {
            "jpeg": photo(),
            "png": photo("PNG"),
            "webp": photo("WEBP"),
            "transparent": photo("PNG", mode="RGBA"),
            "grayscale": photo("PNG", mode="L"),
            "palette": photo("PNG", mode="P"),
            "cmyk": photo("JPEG", mode="CMYK"),
            "16-bit": photo("PNG", mode="I;16"),
            "rotated": photo(exif=exif),
        }
        for name, data in samples.items():
            with self.subTest(name):
                response = self.send(data)
                self.assertEqual(response.status_code, 200)
                self.assertIn(response.json["label"], ("cat", "dog"))
                self.assertTrue(0.5 <= response.json["confidence"] <= 1)

    def test_large_and_rotated_photos_are_shrunk_and_turned(self):
        exif = Image.Exif()
        exif[0x0112] = 6
        for format in ("JPEG", "PNG"):
            with self.subTest(format):
                image = read_image(BytesIO(photo(format, size=(3000, 1500), exif=exif)))
                self.assertEqual((image.mode, image.size), ("RGB", (256, 512)))

    def test_refuses_files_that_are_not_allowed_images(self):
        samples = {
            "empty": b"",
            "html": b"<script>alert(1)</script>",
            "svg": b'<svg xmlns="http://www.w3.org/2000/svg" onload="alert(1)"/>',
            "gif": photo("GIF"),
            "postscript": b"%!PS-Adobe-3.0 EPSF-3.0\n%%BoundingBox: 0 0 99 99\n",
            "fake jpeg": b"\xff\xd8\xff" + b"A" * 500,
        }
        for name, data in samples.items():
            with self.subTest(name):
                self.assert_refused(self.send(data), 400, "not a valid")

    def test_refuses_truncated_image(self):
        data = photo("PNG", size=(900, 900))
        self.assert_refused(self.send(data[: len(data) // 2]), 400, "damaged")

    def test_refuses_bad_dimensions(self):
        self.assert_refused(self.send(photo(size=(31, 500))), 400, "too small")
        self.assert_refused(self.send(png_bomb(6000, 6000)), 400, "too large")
        self.assertEqual(self.send(png_bomb(60000, 60000)).status_code, 400)

    def test_refuses_oversized_upload(self):
        self.assert_refused(self.send(b"A" * (9 * 1024 * 1024)), 413, "too big")

    def test_refuses_missing_or_multiple_files(self):
        self.assert_refused(self.client.post("/classify"), 400, "one photo")
        self.assert_refused(self.client.post("/classify", data={"image": "text"}), 400, "one photo")
        two = {"image": [(BytesIO(photo()), "a.jpg"), (BytesIO(photo()), "b.jpg")]}
        self.assert_refused(self.client.post("/classify", data=two), 400, "one photo")

    def test_hostile_filename_is_ignored(self):
        response = self.send(photo(), "../../<img src=x onerror=alert(1)>.php")
        self.assertEqual(response.status_code, 200)
        self.assertNotIn(b"onerror", response.data)

    def test_refuses_when_busy_and_recovers(self):
        with patch.object(service, "WAIT_SECONDS", 0.01):
            for _ in range(service.MAX_CONCURRENT):
                service.slots.acquire()
            self.assert_refused(self.send(photo()), 503, "busy")
            for _ in range(service.MAX_CONCURRENT):
                service.slots.release()
        for _ in range(service.MAX_CONCURRENT + 1):
            self.send(b"bad")  # refused uploads must give their slot back
        self.assertEqual(self.send(photo()).status_code, 200)

    def test_internal_errors_do_not_leak(self):
        with patch.object(service, "classify", side_effect=RuntimeError("secret")), self.assertLogs(service.app.logger):
            response = self.send(photo())
        self.assertEqual(response.status_code, 500)
        self.assertNotIn(b"secret", response.data)

    def test_reports_missing_model(self):
        with patch.object(service, "model", None):
            self.assert_refused(self.send(photo()), 503, "not been trained")

    def test_security_headers(self):
        for path in ("/", "/missing", "/static/app.js"):
            with self.subTest(path), self.client.get(path) as response:
                self.assertIn("default-src 'none'", response.headers["Content-Security-Policy"])
                self.assertEqual(response.headers["X-Content-Type-Options"], "nosniff")


if __name__ == "__main__":
    unittest.main()
