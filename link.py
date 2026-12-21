"""Ephemeral, per-pod session. No credentials are stored in the repository."""

import hashlib
import http.client
import json
import os
import secrets
import socket
import time
import urllib.error
import urllib.request
from pathlib import Path


def sha(b):
    return hashlib.sha256(b).hexdigest()


# TimeoutError, connection resets and URLError are OSError subclasses.
NETWORK_ERRORS = (OSError, http.client.HTTPException)


def notify(link, **event):
    """Best effort telemetry. Registration, input gates and final artifacts stay strict."""
    try:
        return link.event(**event)
    except NETWORK_ERRORS as exc:
        print(
            f"WARNING {event['phase']} undelivered ({type(exc).__name__})", flush=True
        )
        return False


class Link:
    def __init__(self, mode, token=None):
        self.base = os.environ["HUB"] + "/" + mode + "/"
        assert self.base.startswith("https://") and self.base.endswith(
            ".trycloudflare.com/" + mode + "/"
        )
        self.token = secrets.token_hex(32)
        self.opener = urllib.request.build_opener(NoRedirect())
        if token:
            self.token = token
            return
        for i in range(150):
            status = self.request("register", socket.gethostname().encode())
            if status == b"ready":
                return
            assert status == b"pending"
            time.sleep(4)
        raise TimeoutError("unapproved pod")

    def request(self, name, data=None, attempts=8):
        head = {"Authorization": "Bearer " + self.token, "Cache-Control": "no-store"}
        if data is not None:
            head["X-SHA256"] = sha(data)
        timeout = 30 if name == "event" else 120
        deadline = time.monotonic() + 180
        for k in range(attempts):
            try:
                req = urllib.request.Request(self.base + name, data=data, headers=head)
                remaining = max(1, deadline - time.monotonic())
                with self.opener.open(req, timeout=min(timeout, remaining)) as f:
                    result = f.read()
                    if sha(result) != f.headers["X-SHA256"]:
                        raise http.client.HTTPException(
                            "relay response digest mismatch"
                        )
                    return result
            except NETWORK_ERRORS as exc:
                if isinstance(exc, urllib.error.HTTPError):
                    exc.close()
                    if exc.code not in (408, 429) and not 500 <= exc.code < 600:
                        raise
                delay = min(2**k, 48)
                if k + 1 >= attempts or time.monotonic() + delay >= deadline:
                    raise
                print(
                    f"WARNING relay {name} {type(exc).__name__}, retry {k + 1} in {delay}s",
                    flush=True,
                )
                time.sleep(delay)
        raise ValueError("attempts must be positive")

    def put(self, path, key):
        data = Path(path).read_bytes()
        assert self.request("result/" + key, data).decode() == sha(data)
        return sha(data)

    def event(self, **kw):
        b = json.dumps({"time": time.time(), **kw}, allow_nan=False).encode()
        print(b.decode(), flush=True)
        return self.request("event", b) == b"stop"


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None
