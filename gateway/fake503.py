"""Faux Gemini en surcharge : répond toujours 503, pour tester la bascule."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

BODY = b'{"error":{"code":503,"message":"high demand","status":"UNAVAILABLE"}}'


class AlwaysOverloaded(BaseHTTPRequestHandler):
    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        self.send_response(503)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(BODY)))
        self.end_headers()
        self.wfile.write(BODY)

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", 4999), AlwaysOverloaded).serve_forever()
