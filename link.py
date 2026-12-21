"""Ephemeral, per-pod session. No credentials are stored in the repository."""

import hashlib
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

    def request(self, name, data=None, attempts=5):
        head = {"Authorization": "Bearer " + self.token, "Cache-Control": "no-store"}
        if data is not None:
            head["X-SHA256"] = sha(data)
        for k in range(attempts):
            try:
                req = urllib.request.Request(self.base + name, data=data, headers=head)
                with self.opener.open(req, timeout=60) as f:
                    result = f.read()
                    assert sha(result) == f.headers["X-SHA256"]
                    return result
            except (OSError, ValueError, AssertionError):
                if k == attempts - 1:
                    raise
                time.sleep(2**k)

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
