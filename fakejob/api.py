"""Local web server and JSON API.

flask --app fakejob.api run
"""

from flask import Flask, jsonify, request, send_from_directory

from .model import ROOT, analyse

MAX_CHARACTERS = 20_000


def create_app() -> Flask:
    app = Flask(__name__, static_folder=None)
    app.config["MAX_CONTENT_LENGTH"] = 200_000

    @app.get("/")
    def index():
        return send_from_directory(ROOT, "index.html")

    @app.get("/web/<path:name>")
    def web(name):
        return send_from_directory(ROOT / "web", name)

    @app.get("/reports/metrics.json")
    def metrics():
        return send_from_directory(ROOT / "reports", "metrics.json")

    @app.post("/api/analyse")
    def analyse_posting():
        body = request.get_json(silent=True)
        text = body.get("text") if isinstance(body, dict) else None
        if not isinstance(text, str) or not text.strip():
            return jsonify(error='Send JSON with a non-empty "text" string.'), 400
        if len(text) > MAX_CHARACTERS:
            return jsonify(error=f"The posting is over {MAX_CHARACTERS} characters."), 413
        return jsonify(analyse(text))

    return app
