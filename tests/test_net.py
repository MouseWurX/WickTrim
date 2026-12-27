"""Downloads on a line that drops, from a server that asks for patience."""
import http.server
import threading

import pytest

from wicktrim import net, text


@pytest.fixture
def server(monkeypatch):
    """answers[i] is what the i-th request gets: "drop", "short", a code, or "ok" """
    answers, asked = [], []

    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            asked.append(self.headers.get("Range"))
            a = answers.pop(0) if answers else "ok"
            if a == "drop":
                self.connection.close()
                return
            body = b"0123456789"
            if self.headers.get("Range") and a in ("ok", "short"):
                first, last = map(int, self.headers["Range"][6:].split("-"))
                body, a = body[first:last + 1], a if a == "short" else 206
            self.send_response(200 if a in ("ok", "short") else a)
            if a == 429:
                self.send_header("Retry-After", "77")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body[:3] if a == "short" else body)

        def log_message(self, *_):
            pass
    s = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    waited = []
    monkeypatch.setattr(net.time, "sleep", waited.append)
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    yield f"http://127.0.0.1:{s.server_port}/f", answers, asked, waited
    s.shutdown()
    s.server_close()


def test_a_line_that_drops_is_tried_again(server):
    url, answers, asked, waited = server
    answers += ["drop", "short", 503, 429]
    said = []
    assert net.read(url, say=said.append) == b"0123456789"
    assert waited == [5, 10, 20, 77] and len(said) == 4   # the server's own wait counts


def test_a_part_of_a_file(server):
    url, answers, asked, waited = server
    answers += ["drop"]
    f = text.Far(url, 10)
    f.seek(4)
    assert f.read(3) == b"456" and f.tell() == 7 and asked[-1] == "bytes=4-6"


def test_what_does_not_pass_is_not_tried_again(server):
    url, answers, asked, waited = server
    answers += [404]
    with pytest.raises(OSError):
        net.read(url)
    assert waited == [] and not net.passes(OSError(28, "disk full"))


def test_it_ends_at_last(server):
    url, answers, asked, waited = server
    answers += ["drop"] * 50
    with pytest.raises((OSError, net.http.client.HTTPException)):
        net.read(url, say=lambda *_: None)
    assert len(waited) == len(net.WAITS) and sum(waited) > 900


def test_a_text_is_whole_although_the_line_drops(server, tmp_path):
    url, answers, asked, waited = server
    answers += ["drop", 500]
    assert open(text.once(str(tmp_path), "code", lambda part: text.download(url).decode())["train"]).read() == "0123456789"
