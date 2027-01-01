import argparse
import json
import logging
import pickle
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pandas as pd
from mimic_predict import make_predictions

MAX_REQUEST_BYTES = 10 * 1024 * 1024
INTERNAL_NOTE_ID = "http-request"
logger = logging.getLogger(__name__)


class RequestValidationError(Exception):
    pass


def load_model():
    required_assets = [
        Path("assets/kiri_dicts.pkl"),
        Path("assets/abbr_dict.pkl"),
        Path("assets/term_extension.csv"),
    ]
    missing_assets = [str(path) for path in required_assets if not path.is_file()]
    if missing_assets:
        raise FileNotFoundError(
            "Missing inference assets: "
            + ", ".join(missing_assets)
            + ". Build the inference environment before starting the API."
        )

    with required_assets[0].open("rb") as model_file:
        return pickle.load(model_file)


def predict_note(payload, kiri_dicts):
    if not isinstance(payload, dict):
        raise RequestValidationError("The request body must be a JSON object.")

    text = payload.get("text")
    if not isinstance(text, str):
        raise RequestValidationError("'text' must be a string.")

    note_id = payload.get("note_id", "note")
    if isinstance(note_id, bool) or not isinstance(note_id, (str, int)):
        raise RequestValidationError("'note_id' must be a string or integer.")
    if isinstance(note_id, str) and not note_id.strip():
        raise RequestValidationError("'note_id' must not be empty.")

    texts = pd.Series([text], index=[INTERNAL_NOTE_ID])
    non_mimic = bool(payload.get("non_mimic", True))
    predictions = make_predictions(
        texts, kiri_dicts[0], kiri_dicts[1], submission=True, non_mimic=non_mimic
    )
    annotations = [
        {
            "start": int(annotation.start),
            "end": int(annotation.end),
            "concept_id": int(annotation.concept_id),
            "text": text[int(annotation.start) : int(annotation.end)],
        }
        for annotation in predictions.itertuples(index=False)
    ]
    return {"note_id": note_id, "annotations": annotations}


def make_handler(kiri_dicts):
    class PredictionHandler(BaseHTTPRequestHandler):
        def _send_json(self, status, response):
            body = json.dumps(response).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/health":
                self._send_json(200, {"status": "ok"})
            else:
                self._send_json(404, {"error": "Not found."})

        def do_POST(self):
            if self.path != "/predict":
                self._send_json(404, {"error": "Not found."})
                return

            try:
                content_length = int(self.headers.get("Content-Length", ""))
            except ValueError:
                self._send_json(400, {"error": "A valid Content-Length is required."})
                return
            if content_length < 0:
                self._send_json(400, {"error": "Content-Length must not be negative."})
                return
            if content_length > MAX_REQUEST_BYTES:
                self._send_json(413, {"error": "Request body is too large."})
                return

            try:
                payload = json.loads(self.rfile.read(content_length))
                response = predict_note(payload, kiri_dicts)
            except (json.JSONDecodeError, UnicodeDecodeError):
                self._send_json(400, {"error": "Request body must contain valid JSON."})
            except RequestValidationError as error:
                self._send_json(400, {"error": str(error)})
            except Exception:
                logger.exception("Prediction failed")
                self._send_json(500, {"error": "Prediction failed."})
            else:
                self._send_json(200, response)

    return PredictionHandler


def main():
    parser = argparse.ArgumentParser(
        description="Serve the 1st-place SNOMED CT solution over HTTP."
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    kiri_dicts = load_model()
    server = HTTPServer((args.host, args.port), make_handler(kiri_dicts))
    logger.info("Serving on http://%s:%s", args.host, args.port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logger.info("Stopping HTTP server")
    finally:
        server.server_close()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
