"""Cat or dog? A small web service that classifies an uploaded photo."""

from threading import BoundedSemaphore

from flask import Flask, jsonify, render_template, request
from werkzeug.exceptions import HTTPException

from classifier import classify, load_model
from images import BadImage, read_image

MAX_UPLOAD_MB = 8
# Decoding and classifying use the most memory, so photos take turns.
MAX_CONCURRENT = 1
WAIT_SECONDS = 5

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024
app.config["MAX_FORM_PARTS"] = 5

model = load_model()
slots = BoundedSemaphore(MAX_CONCURRENT)


def fail(message, status):
    return jsonify(error=message), status


@app.get("/")
def index():
    return render_template("index.html", max_mb=MAX_UPLOAD_MB)


@app.post("/classify")
def classify_upload():
    uploads = request.files.getlist("image")
    if len(uploads) != 1 or not uploads[0].filename:
        return fail("Choose one photo to upload.", 400)
    if model is None:
        return fail("The model has not been trained yet, so photos can't be checked.", 503)

    if not slots.acquire(timeout=WAIT_SECONDS):
        return fail("The server is busy. Try again in a moment.", 503)
    try:
        # The upload is never saved under a name the user picked, or kept afterwards.
        label, confidence = classify(model, read_image(uploads[0].stream))
    except BadImage as error:
        return fail(str(error), 400)
    finally:
        slots.release()
    return jsonify(label=label, confidence=round(confidence, 4))


@app.errorhandler(413)
def too_large(_error):
    return fail(f"That upload is too big. The limit is {MAX_UPLOAD_MB} MB.", 413)


@app.errorhandler(HTTPException)
def http_error(error):
    return fail(error.name, error.code)


@app.errorhandler(Exception)
def unexpected_error(error):
    # Details go to the server log, never to the user.
    app.logger.error("Unhandled error", exc_info=error)
    return fail("Something went wrong.", 500)


@app.after_request
def security_headers(response):
    response.headers["Content-Security-Policy"] = (
        "default-src 'none'; script-src 'self'; style-src 'self'; "
        "img-src blob:; connect-src 'self'; "
        "base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
    )
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    return response


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
