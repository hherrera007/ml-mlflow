"""Servir el HTML y conectar sus peticiones con la API sin modificar el REST.

Uso: pipenv run python frontend/server.py
La página vive en :8080 y este puente reenvía solo /health y /predict a :8000.
El navegador llama a su propio origen, evitando necesitar CORS en FastAPI.
"""

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

PAGE = Path(__file__).with_name("index.html")


class Handler(BaseHTTPRequestHandler):
    def respond(self, status, body, content_type="application/json; charset=utf-8"):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def forward(self, endpoint, body=None):
        # Destino fijo configurado al arrancar: el navegador no elige URLs externas.
        request = Request(self.server.api_url + endpoint, data=body,
                          headers={"Content-Type": "application/json"},
                          method="POST" if body is not None else "GET")
        try:
            with urlopen(request, timeout=15) as response:
                self.respond(response.status, response.read())
        except HTTPError as exc:
            self.respond(exc.code, exc.read())
        except (URLError, TimeoutError, OSError):
            self.respond(502, json.dumps({"detail": "No se pudo conectar con la API. Inicia pipenv run api y vuelve a intentar."}).encode())

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self.respond(200, PAGE.read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/api/health":
            self.forward("/health")
        else:
            self.respond(404, b'{"detail":"Ruta no encontrada"}')

    def do_POST(self):
        if self.path != "/api/predict":
            self.respond(404, b'{"detail":"Ruta no encontrada"}')
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        if not 0 < length <= 4096:
            self.respond(400, b'{"detail":"Tamano de entrada no valido"}')
            return
        self.forward("/predict", self.rfile.read(length))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Interfaz independiente para el clasificador Iris.")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--api-url", default="http://127.0.0.1:8000")
    args = parser.parse_args()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    server.api_url = args.api_url.rstrip("/")
    print(f"Interfaz: http://127.0.0.1:{args.port} | API: {server.api_url}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
