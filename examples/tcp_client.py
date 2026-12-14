"""Minimal TCP client: send one JSON message, wait for the server's acknowledgment.

Start examples/tcp_server.py first, then run:
    python examples/tcp_client.py

connect() performs TCP's three-way handshake (SYN, SYN-ACK, ACK) with the
server. The two programs are separate OS processes with separate memory: the
only thing they share is the byte stream over the loopback connection.
"""

import json
import os
import socket
import struct

HOST, PORT = "127.0.0.1", 50007


def recv_exact(sock: socket.socket, n: int) -> bytes:
    data = b""
    while len(data) < n:
        chunk = sock.recv(n - len(data))
        if not chunk:
            raise ConnectionError("connection closed before the message was complete")
        data += chunk
    return data


def main() -> None:
    with socket.create_connection((HOST, PORT), timeout=10) as sock:
        print(f"[client pid {os.getpid()}] connected to {HOST}:{PORT} "
              f"from local port {sock.getsockname()[1]}")
        message = {"type": "HELLO", "id": "m1", "text": "hello from the client"}
        body = json.dumps(message).encode("utf-8")
        sock.sendall(struct.pack("!I", len(body)) + body)
        print(f"[client] sent {len(body)} bytes: {message}")

        (length,) = struct.unpack("!I", recv_exact(sock, 4))
        reply = json.loads(recv_exact(sock, length).decode("utf-8"))
        print(f"[client] received: {reply}")
    print("[client] connection closed")


if __name__ == "__main__":
    main()
