import base64
import binascii
import io
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from socketserver import TCPServer
from urllib.parse import parse_qs, urlsplit

from .context_pack import build_context_pack, build_resume_pack
from .store import ID_RE, MAX_IMAGE


def decode_image(encoded):
    if encoded is None:
        return None
    if not isinstance(encoded, str) or len(encoded) > 4 * ((MAX_IMAGE + 2) // 3):
        raise ValueError("Invalid or oversized attachment")
    try:
        return base64.b64decode(encoded, validate=True)
    except binascii.Error as exc:
        raise ValueError("Invalid image encoding") from exc


class _LoopbackServer(ThreadingHTTPServer):
    def server_bind(self):
        # HTTPServer resolves its own address with getfqdn(). This server
        # only binds numeric IPv4 loopback, even when DNS is unavailable.
        TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]


def make_server(book, port, engine=None, demo=False):
    assets = files("elephas").joinpath("web")
    static = {
        "/favicon.png": ("favicon.png", "image/png"),
        "/": ("index.html", "text/html; charset=utf-8"),
        "/app.js": ("app.js", "text/javascript; charset=utf-8"),
        "/style.css": ("style.css", "text/css; charset=utf-8"),
        "/serif.woff2": ("serif.woff2", "font/woff2"),
        "/sans.woff2": ("sans.woff2", "font/woff2"),
    }

    class Handler(BaseHTTPRequestHandler):
        server_version = "Elephas"

        def log_message(self, *args):
            pass

        def send(self, status, data, mime="application/json"):
            if mime == "application/json":
                data = json.dumps(data, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; img-src 'self' blob:; frame-ancestors 'none'; form-action 'self'; base-uri 'none'",
            )
            self.end_headers()
            self.wfile.write(data)

        def dispatch(self, method):
            host = self.headers.get("Host", "")
            if host not in {
                f"127.0.0.1:{self.server.server_port}",
                f"localhost:{self.server.server_port}",
            }:
                return self.send(403, {"error": "Local host required"})
            origin = self.headers.get("Origin")
            if origin is not None and origin != "http://" + host:
                return self.send(403, {"error": "Local origin required"})
            route = urlsplit(self.path)
            path = route.path
            if method == "GET" and path in static:
                name, mime = static[path]
                return self.send(200, assets.joinpath(name).read_bytes(), mime)
            if method == "GET" and path == "/api/info":
                return self.send(
                    200,
                    {
                        "demo": demo,
                        "engine": "Nemotron NVFP4" if engine else "SQLite FTS5",
                        **({"gpu": engine.runtime} if engine else {}),
                    },
                )
            if method == "GET" and path == "/api/checkpoints":
                return self.send(200, book.list_checkpoints())
            if method == "GET" and path == "/api/pack":
                q = {k: v[-1] for k, v in parse_qs(route.query).items()}
                packed = build_context_pack(
                    book,
                    q.get("q", ""),
                    scope=q.get("scope", "owner"),
                    as_of=q.get("as_of"),
                    engine=engine,
                    token_budget=int(q.get("budget", "1200")),
                    max_items=int(q.get("limit", "8")),
                    include_pinned=q.get("include_pinned", "1") != "0",
                    allow_low_confidence=q.get("allow_low_confidence") == "1",
                )
                return self.send(200, packed)
            if method == "GET" and path == "/api/notes":
                q = {k: v[-1] for k, v in parse_qs(route.query).items()}
                rows = book.search(
                    q.get("q", ""),
                    scope=q.get("scope", "all"),
                    history=q.get("history") == "1",
                    as_of=q.get("as_of"),
                    limit=int(q.get("limit", "50")),
                    offset=int(q.get("offset", "0")),
                    revisions=q.get("revisions") == "1",
                    engine=engine,
                    allow_low_confidence=q.get("allow_low_confidence") == "1",
                )
                return self.send(200, rows)
            parts = path.strip("/").split("/")
            if (
                method == "GET"
                and len(parts) == 4
                and parts[:2] == ["api", "notes"]
                and ID_RE.fullmatch(parts[2])
            ):
                if parts[3] == "history":
                    return self.send(200, book.history(parts[2]))
                if parts[3] == "image":
                    mime, data = book.asset(parts[2])
                    return self.send(200, data, mime)
            if method == "POST" and path in {"/api/notes", "/api/similar", "/api/checkpoints", "/api/resume", "/api/preflight"}:
                if self.headers.get_content_type() != "application/json":
                    return self.send(415, {"error": "Use application/json"})
                n = int(self.headers.get("Content-Length", "0"))
                if not 0 < n <= MAX_IMAGE * 4 // 3 + 180000:
                    return self.send(
                        413, {"error": "Missing or oversized request body"}
                    )
                if path in {"/api/checkpoints", "/api/preflight"}:
                    from .preflight import read_object

                    if n > 65536:
                        return self.send(413, {"error": "Oversized checkpoint or action"})
                    payload = read_object(io.BytesIO(self.rfile.read(n)))
                else:
                    payload = json.loads(self.rfile.read(n))
                if not isinstance(payload, dict):
                    raise ValueError("Expected a JSON object")
                image = decode_image(payload.pop("image_b64", None))
                if path == "/api/preflight":
                    from .preflight import preflight

                    return self.send(200, preflight(
                        book, payload.get("topic"), payload.get("checkpoint_id"), payload.get("action"),
                    ))
                if path == "/api/checkpoints":
                    return self.send(
                        201,
                        book.save_checkpoint(
                            topic=payload.get("topic", ""),
                            goal=payload.get("goal", ""),
                            next_step=payload.get("next_step", ""),
                            rejected=payload.get("rejected"),
                            open_questions=payload.get("open_questions"),
                            receipts=payload.get("receipts"),
                            spark_receipts=payload.get("spark_receipts"),
                            action=payload.get("action"),
                            source=payload.get("source", ""),
                            at=payload.get("at"),
                        ),
                    )
                if path == "/api/resume":
                    return self.send(
                        200,
                        build_resume_pack(
                            book,
                            payload.get("task", ""),
                            topic=payload.get("topic"),
                            summary=payload.get("summary"),
                            scope=payload.get("scope", "owner"),
                            as_of=payload.get("as_of"),
                            engine=engine,
                            token_budget=int(payload.get("token_budget", 1500)),
                            include_pinned=bool(payload.get("include_pinned", True)),
                            include_images=bool(payload.get("include_images", True)),
                            allow_low_confidence=bool(payload.get("allow_low_confidence", False)),
                        ),
                    )
                if path == "/api/similar":
                    if image is None:
                        raise ValueError("Choose an image")
                    allow_low = bool(payload.get("allow_low_confidence", False))
                    return self.send(
                        200,
                        book.search(
                            picture=image,
                            scope="images",
                            engine=engine,
                            allow_low_confidence=allow_low,
                        ),
                    )
                if not {
                    "title",
                    "quote",
                    "source",
                } <= payload.keys() or payload.keys() - {
                    "title",
                    "quote",
                    "source",
                    "context",
                    "role",
                    "at",
                    "replaces",
                    "pinned",
                }:
                    raise ValueError(
                        "Supply title, quote and source, with optional context, role, timestamp, pinned and predecessor"
                    )
                pinned = payload.pop("pinned", None)
                if pinned is not None and not isinstance(pinned, bool):
                    raise ValueError("pinned must be a boolean")
                if any(
                    not isinstance(v, str) for v in payload.values() if v is not None
                ):
                    raise ValueError("Expected text fields")
                return self.send(
                    201, book.remember(**payload, pinned=pinned, image=image)
                )
            return self.send(404, {"error": "Not found"})

        def handle_request(self, method):
            try:
                self.dispatch(method)
            except (BrokenPipeError, ConnectionResetError):
                return
            except KeyError as exc:
                self.send(404, {"error": str(exc)})
            except (ValueError, TypeError, OverflowError) as exc:
                self.send(400, {"error": str(exc)})
            except Exception:
                import logging

                logging.exception("Elephas request failed")
                self.send(
                    500, {"error": "Notebook operation failed. See the server log."}
                )

        def do_GET(self):
            self.handle_request("GET")

        def do_POST(self):
            self.handle_request("POST")

    return _LoopbackServer(("127.0.0.1", port), Handler)


def serve(book, port, engine=None, demo=False):
    with make_server(book, port, engine, demo) as server:
        print(
            f"Elephas is ready at http://127.0.0.1:{server.server_port}  ({book.path})",
            flush=True,
        )
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
