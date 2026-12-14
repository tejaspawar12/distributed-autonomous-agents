"""Minimal TCP server: receive one JSON message, reply with an acknowledgment.

Run in one terminal:
    python examples/tcp_server.py
then in a second terminal:
    python examples/tcp_client.py

What happens, step by step:
  1. socket()  - create a TCP socket (AF_INET = IPv4, SOCK_STREAM = TCP)
  2. bind()    - claim 127.0.0.1:PORT (loopback: only this machine can connect)
  3. listen()  - start accepting connection attempts
  4. accept()  - block until a client connects; returns a NEW socket for that client
  5. recv/send - exchange bytes with that client
  6. close()   - end the connection

TCP delivers a reliable, ordered stream of BYTES, not messages. So both sides
agree on "framing": every message is a 4-byte big-endian length, then that
many bytes of UTF-8 JSON. The receiver reads exactly 4 bytes, then exactly
that many bytes, no matter how the network splits them into recv() calls.
"""

import json
import os
import socket
import struct

HOST, PORT = "127.0.0.1", 50007  # loopback address; port must match the client


def recv_exact(sock: socket.socket, n: int) -> bytes:
    """recv() may return fewer bytes than asked for, so loop until we have n."""
    data = b""
    while len(data) < n:
        chunk = sock.recv(n - len(data))
        if not chunk:  # empty bytes = the peer closed the connection
            raise ConnectionError("connection closed before the message was complete")
        data += chunk
    return data


def recv_message(sock: socket.socket) -> dict:
    (length,) = struct.unpack("!I", recv_exact(sock, 4))  # "!I" = network-order uint32
    return json.loads(recv_exact(sock, length).decode("utf-8"))


def send_message(sock: socket.socket, message: dict) -> None:
    body = json.dumps(message).encode("utf-8")
    sock.sendall(struct.pack("!I", len(body)) + body)  # sendall loops until all bytes are sent


def main() -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)  # allow quick restarts
        server.bind((HOST, PORT))
        server.listen()
        server.settimeout(60)  # never wait forever for a client
        print(f"[server pid {os.getpid()}] listening on {HOST}:{PORT}")

        conn, address = server.accept()
        with conn:
            conn.settimeout(10)
            print(f"[server] connection from {address}")
            message = recv_message(conn)
            print(f"[server] received: {message}")
            send_message(conn, {"type": "ACK", "for": message.get("id"), "server_pid": os.getpid()})
            print("[server] sent ACK, closing")


if __name__ == "__main__":
    main()
