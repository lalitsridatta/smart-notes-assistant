"""Exercise the shipped classifier and SQLite through the real HTTP handlers."""
from contextlib import contextmanager
from http.client import HTTPConnection
from http.server import HTTPServer
import json
from threading import Thread

import pytest
import torch
from sentence_transformers import SentenceTransformer

import app
from models.v2_minilm import ENCODER


@pytest.fixture(scope="module")
def classifier():
    torch.set_num_threads(2)
    model, threshold = app.load_model(app.OTHER_MODEL_PATH)
    encoder = SentenceTransformer(ENCODER, device="cpu", local_files_only=True)
    return encoder, model, threshold


@contextmanager
def running_app(monkeypatch, classifier, database):
    from queue import Queue

    started = Queue()

    class TestServer(HTTPServer):
        def serve_forever(self):
            started.put(self)
            super().serve_forever()

    monkeypatch.setattr(app, "HTTPServer", TestServer)
    worker = Thread(target=app.serve, args=(*classifier, database, 0), daemon=True)
    worker.start()
    server = started.get(timeout=10)
    try:
        yield server.server_port
    finally:
        server.shutdown()
        worker.join(timeout=10)
        assert not worker.is_alive()


def request(port, method, path, payload=None):
    connection = HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        body = None if payload is None else json.dumps(payload)
        connection.request(method, path, body, {"Content-Type": "application/json"})
        response = connection.getresponse()
        return response.status, json.loads(response.read())
    finally:
        connection.close()


def test_classification_and_invalid_input(monkeypatch, classifier, tmp_path):
    with running_app(monkeypatch, classifier, tmp_path / "notes.sqlite3") as port:
        assert request(port, "POST", "/classify", {"text": "lift weights"}) == (
            200, {"category": "Study", "uncertain": True}
        )
        assert request(port, "POST", "/classify", {"text": " "})[0] == 400
        assert request(port, "POST", "/classify", {"text": 123})[0] == 400


def test_import_filter_search_and_restart(monkeypatch, classifier, tmp_path):
    database = tmp_path / "notes.sqlite3"
    starter_ids = {f"N{i:03d}" for i in range(1, 13)}
    with running_app(monkeypatch, classifier, database) as port:
        assert request(port, "POST", "/import") == (200, {"added": 12})
        assert request(port, "POST", "/import") == (200, {"added": 0})
        assert {note["id"] for note in request(port, "GET", "/notes")[1]} == starter_ids
        saved = []
        for _ in range(3):
            status, note = request(port, "POST", "/notes", {"text": "lift weights"})
            assert status == 201 and note["uncertain"] is True
            assert note["id"] not in starter_ids
            saved.append(note)
        assert len({note["id"] for note in saved}) == 3
        assert saved[0] in request(port, "GET", "/notes?category=Study")[1]
        assert any(note["id"] == "N007" for note in request(port, "GET", "/notes?q=hotel")[1])
    with running_app(monkeypatch, classifier, database) as port:
        notes = request(port, "GET", "/notes")[1]
        assert len(notes) == 15 and all(note in notes for note in saved)
