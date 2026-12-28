"""The clients' side of the sockets of ordinary_decoding.py: counts and hashes what arrives. Standard library only.

  python3 stream_reader.py FD [FD ...]      one open socket for each client, in the order of the clients

An event is one line `data: {"id":<request>,"t":[token ids],"text":"..."}` with a blank line behind it. When all
sockets are closed by the sender, one JSON line goes to stdout: for each client the number of events, of tokens and
of bytes, the sha256 of all its text joined, and the number of bytes behind the last complete event.
"""

from __future__ import annotations

import hashlib
import json
import selectors
import socket
import sys

PREFIX = b"data: "
END = b"\n\n"


class Client:
    def __init__(self) -> None:
        self.events = self.tokens = self.bytes = 0
        self.text = hashlib.sha256()
        self.rest = b""

    def feed(self, data: bytes) -> None:
        self.bytes += len(data)
        *events, self.rest = (self.rest + data).split(END)
        for event in events:
            if not event.startswith(PREFIX):
                raise ValueError("an event does not begin with 'data: '")
            content = json.loads(event[len(PREFIX):])
            self.events += 1
            self.tokens += len(content["t"])
            self.text.update(content["text"].encode("utf-8"))

    def report(self) -> dict:
        return {"events": self.events, "tokens": self.tokens, "bytes": self.bytes,
                "sha256": self.text.hexdigest(), "rest": len(self.rest)}


def read_all(sockets: list[socket.socket]) -> list[dict]:
    clients = [Client() for _ in sockets]
    with selectors.DefaultSelector() as selector:
        for sock, client in zip(sockets, clients):
            selector.register(sock, selectors.EVENT_READ, client)
        while selector.get_map():
            for key, _ in selector.select():
                data = key.fileobj.recv(65536)
                if data:
                    key.data.feed(data)
                else:
                    selector.unregister(key.fileobj)
                    key.fileobj.close()
    return [client.report() for client in clients]


def main(argv: list[str] | None = None) -> int:
    fds = [int(word) for word in (sys.argv[1:] if argv is None else argv)]
    if not fds:
        print("usage: stream_reader.py FD [FD ...]", file=sys.stderr)
        return 2
    print(json.dumps({"clients": read_all([socket.socket(fileno=fd) for fd in fds])}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
