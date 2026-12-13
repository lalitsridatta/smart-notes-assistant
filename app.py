"""Local notes app backed by SQLite and the trained V2 classifier."""
import argparse
from contextlib import closing
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import sqlite3
from urllib.parse import parse_qs, urlsplit
from uuid import uuid4

from models.experiment_v2_other import OTHER_MODEL_PATH, predict
from models.v2_minilm import ENCODER, ROOT, encode, load_model


def serve(encoder, model, threshold, database, port):
    database = str(Path(database).resolve()) if database != ":memory:" else database
    version = {
        "instance": uuid4().hex[:8],
        "pid": os.getpid(),
        "model": OTHER_MODEL_PATH.name,
        "model_sha256": sha256(OTHER_MODEL_PATH.read_bytes()).hexdigest()[:12],
        "threshold": threshold,
        "database": Path(database).name,
    }

    def classify(text):
        probabilities = model.predict_proba(encode(encoder, [text]))
        categories, flags = predict(probabilities, model.classes_, threshold)
        return {"category": str(categories[0]), "uncertain": bool(flags[0])}

    with closing(sqlite3.connect(database)) as db:
        db.row_factory = sqlite3.Row
        db.execute("CREATE TABLE IF NOT EXISTS notes (id TEXT PRIMARY KEY, text TEXT, category TEXT, uncertain INTEGER)")
        db.commit()

        class Handler(BaseHTTPRequestHandler):
            def reply(self, content, status=200, html=False):
                body = content.encode("utf-8") if html else json.dumps(content).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", ("text/html" if html else "application/json") + "; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Smart-Notes-Instance", version["instance"])
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                url = urlsplit(self.path)
                if url.path == "/health":
                    return self.reply(version)
                if url.path == "/":
                    return self.reply((ROOT / "web/index.html").read_text(encoding="utf-8-sig"), html=True)
                if url.path != "/notes":
                    return self.reply({"error": "Not found"}, 404)
                params = parse_qs(url.query)
                category = params.get("category", [""])[0]
                query = params.get("q", [""])[0].strip()
                notes = [dict(row) for row in db.execute("SELECT * FROM notes ORDER BY rowid DESC")
                         if not category or row["category"] == category]
                if query and notes:
                    vectors = encode(encoder, [query, *(note["text"] for note in notes)])
                    scores = vectors[1:] @ vectors[0]
                    notes = [note for score, note in sorted(zip(scores, notes), key=lambda pair: -pair[0])
                             if score >= 0.30][:10]
                for note in notes:
                    note["uncertain"] = bool(note["uncertain"])
                self.reply(notes)

            def do_POST(self):
                if self.path == "/import":
                    starter = json.loads((ROOT / "data/starter_notes.json").read_text(encoding="utf-8"))
                    with db:
                        before = db.total_changes
                        for note in starter:
                            if db.execute("SELECT 1 FROM notes WHERE id = ?", (note["id"],)).fetchone():
                                continue
                            self.insert(note["id"], note["text"], classify(note["text"]))
                    return self.reply({"added": db.total_changes - before})
                if self.path not in ("/notes", "/classify"):
                    return self.reply({"error": "Not found"}, 404)
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                    if not 0 < length <= 16384:
                        raise ValueError()
                    payload = json.loads(self.rfile.read(length))
                    text = payload.get("text") if isinstance(payload, dict) else None
                    if not isinstance(text, str) or not text.strip() or len(text) > 1000:
                        raise ValueError()
                except (ValueError, UnicodeError):
                    return self.reply({"error": "Enter a note of 1 to 1,000 characters."}, 400)
                text = text.strip()
                prediction = classify(text)
                if self.path == "/classify":
                    return self.reply(prediction)
                note_id = str(uuid4())
                with db:
                    self.insert(note_id, text, prediction)
                self.reply({"id": note_id, "text": text, **prediction}, 201)

            def insert(self, note_id, text, prediction):
                db.execute("INSERT INTO notes VALUES (?, ?, ?, ?)",
                           (note_id, text, prediction["category"], prediction["uncertain"]))

        with HTTPServer(("127.0.0.1", port), Handler) as server:
            print(f"Smart Notes is ready at http://127.0.0.1:{port}", flush=True)
            print(f"Model: {OTHER_MODEL_PATH} | threshold: {threshold:.2f} | database: {database} | instance: {version['instance']} | PID: {version['pid']}", flush=True)
            server.serve_forever()


if __name__ == "__main__":
    from sentence_transformers import SentenceTransformer
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--database", default=ROOT / "notes.sqlite3")
    args = parser.parse_args()
    torch.set_num_threads(2)
    model, threshold = load_model(OTHER_MODEL_PATH)
    serve(SentenceTransformer(ENCODER, device="cpu", local_files_only=True),
          model, threshold, args.database, args.port)

