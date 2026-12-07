"""Turns an untrusted upload into a small, plain RGB image, or refuses it."""

from PIL import Image, ImageOps

ALLOWED_FORMATS = ("JPEG", "PNG", "WEBP")
MIN_SIDE = 32
MAX_PIXELS = 25_000_000
# The training photos are all about this size or smaller, so nothing useful is lost.
SHRINK_TO = (512, 512)


class BadImage(Exception):
    """The upload was refused. The message is safe to show to the user."""


def read_image(stream) -> Image.Image:
    # The file name and Content-Type come from the user, so neither is trusted.
    # Pillow inspects the bytes and only the decoders listed above may run.
    try:
        image = Image.open(stream, formats=ALLOWED_FORMATS)
    except Exception as error:
        raise BadImage("That file is not a valid JPEG, PNG or WebP image.") from error

    # Only the header has been read so far. Checking the size before decoding
    # stops a tiny file from expanding into gigabytes of pixels.
    width, height = image.size
    if width * height > MAX_PIXELS:
        raise BadImage("That image is too large. The limit is 25 megapixels.")
    if min(width, height) < MIN_SIDE:
        raise BadImage(f"That image is too small. Each side must be at least {MIN_SIDE} pixels.")

    # Malformed files can fail in many ways here, and all of them mean the same thing.
    # Shrinking right after decoding matters: several full-size copies of a 25 megapixel
    # image would use up a small server's memory.
    try:
        image.draft("RGB", (1024, 1024))  # lets large JPEGs decode at a reduced size
        image = image.convert("RGB")
        image.thumbnail(SHRINK_TO)
        return ImageOps.exif_transpose(image)
    except Exception as error:
        raise BadImage("That image is damaged or incomplete.") from error
