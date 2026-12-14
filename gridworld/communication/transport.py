"""TCP transport: framed message I/O over sockets (standard library only).

Concurrency model (server side)
-------------------------------
* One *accept thread* waits for new connections.
* One *reader thread per connection* receives bytes, reassembles frames,
  decodes and validates them, and puts ``InboundEvent`` objects on a single
  thread-safe ``queue.Queue`` (the inbox). Reader threads never touch the
  simulation.
* The *owner thread* (whoever drives ``SimulationServer``) is the only thread
  that reads the inbox, changes simulation state and sends. Because sends
  happen on one thread, no lock is needed around socket writes.

Why threads and not asyncio: the existing code (V3 simulation, Pygame loop)
is synchronous; a few dozen localhost connections are well within what
threads handle; and the hand-off point (one queue) makes state ownership
explicit. asyncio would scale to more connections but would force async code
through the server and complicate integration with the UI loop.

Blocking is always bounded: sockets have timeouts, the reader loop wakes up
periodically to notice shutdown, and the owner waits on the queue with a
timeout (no busy-waiting).
"""

from __future__ import annotations

import queue
import socket
import threading
import time
from dataclasses import dataclass

from gridworld.communication.protocol import (
    MAX_MESSAGE_BYTES,
    FrameDecoder,
    Message,
    ProtocolError,
    decode,
    encode,
)

LOCALHOST = "127.0.0.1"
RECV_CHUNK = 65536


class ConnectionClosed(ConnectionError):
    """The peer closed the connection (or it broke)."""


@dataclass(frozen=True)
class InboundEvent:
    """Something that happened on a connection, delivered to the owner thread."""

    kind: str  # "connected" | "message" | "invalid" | "closed"
    conn_id: int
    message: Message | None = None
    error: ProtocolError | None = None
    size: int = 0  # bytes of the frame (header + body) for "message"/"invalid"
    decode_s: float = 0.0
    received_at: float = 0.0  # time.monotonic()
    address: tuple | None = None


def _decode_frames(decoder: FrameDecoder, data: bytes) -> list[tuple[Message | ProtocolError, int, float]]:
    """Feed bytes; return (message or error, frame size, decode seconds) per frame.

    Raises ProtocolError only for framing errors (stream cannot be resynchronised).
    """
    out = []
    for frame in decoder.feed(data):
        t0 = time.perf_counter()
        try:
            item: Message | ProtocolError = decode(frame)
        except ProtocolError as exc:  # well-framed but invalid: skip just this message
            item = exc
        out.append((item, len(frame) + 4, time.perf_counter() - t0))
    return out


class MessageConnection:
    """Client-side framed connection (used by agent worker processes)."""

    def __init__(self, sock: socket.socket, max_bytes: int = MAX_MESSAGE_BYTES) -> None:
        self.sock = sock
        self.max_bytes = max_bytes
        self._decoder = FrameDecoder(max_bytes)
        self.bytes_sent = 0
        self.bytes_received = 0

    def send(self, message: Message) -> int:
        frame = encode(message, self.max_bytes)
        self.sock.sendall(frame)
        self.bytes_sent += len(frame)
        return len(frame)

    def send_raw(self, data: bytes) -> None:
        """Send arbitrary bytes (only for fault-injection tests)."""
        self.sock.sendall(data)

    def receive(self, timeout: float) -> list[Message | ProtocolError]:
        """Wait up to ``timeout`` s for data; return the complete messages (or
        per-message errors) it contained. Empty list = nothing arrived."""
        self.sock.settimeout(timeout)
        try:
            data = self.sock.recv(RECV_CHUNK)
        except (socket.timeout, TimeoutError):
            return []
        except OSError as exc:
            raise ConnectionClosed(str(exc)) from None
        if not data:
            raise ConnectionClosed("peer closed the connection")
        self.bytes_received += len(data)
        return [item for item, _, _ in _decode_frames(self._decoder, data)]

    def close(self) -> None:
        try:
            self.sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self.sock.close()


def connect(host: str, port: int, timeout: float = 5.0) -> MessageConnection:
    sock = socket.create_connection((host, port), timeout=timeout)
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)  # small messages: no Nagle delay
    return MessageConnection(sock)


class TcpServer:
    """Accepts connections and feeds decoded messages into ``inbox``."""

    def __init__(self, host: str = LOCALHOST, port: int = 0,
                 max_bytes: int = MAX_MESSAGE_BYTES, poll_interval: float = 0.2,
                 send_timeout: float = 2.0) -> None:
        self.host = host
        self.port = port  # 0 = let the OS pick a free (ephemeral) port
        self.max_bytes = max_bytes
        self.poll_interval = poll_interval
        self.send_timeout = send_timeout
        self.inbox: queue.Queue[InboundEvent] = queue.Queue()
        self._listener: socket.socket | None = None
        self._sockets: dict[int, socket.socket] = {}
        self._threads: list[threading.Thread] = []
        self._next_id = 1
        self._stopping = threading.Event()
        self._lock = threading.Lock()  # guards _sockets/_next_id (accept thread vs owner)

    @property
    def address(self) -> tuple[str, int]:
        assert self._listener is not None, "server not started"
        return self._listener.getsockname()[:2]

    def start(self) -> tuple[str, int]:
        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind((self.host, self.port))
        listener.listen(128)
        listener.settimeout(self.poll_interval)
        self._listener = listener
        thread = threading.Thread(target=self._accept_loop, name="accept", daemon=True)
        thread.start()
        self._threads.append(thread)
        return self.address

    def _accept_loop(self) -> None:
        while not self._stopping.is_set():
            try:
                sock, address = self._listener.accept()
            except (socket.timeout, TimeoutError):
                continue
            except OSError:
                break  # listener closed
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            sock.settimeout(self.poll_interval)
            with self._lock:
                conn_id = self._next_id
                self._next_id += 1
                self._sockets[conn_id] = sock
            self.inbox.put(InboundEvent("connected", conn_id, received_at=time.monotonic(),
                                        address=address))
            reader = threading.Thread(target=self._read_loop, args=(conn_id, sock),
                                      name=f"reader-{conn_id}", daemon=True)
            reader.start()
            self._threads.append(reader)

    def _read_loop(self, conn_id: int, sock: socket.socket) -> None:
        decoder = FrameDecoder(self.max_bytes)
        reason = "peer closed the connection"
        while not self._stopping.is_set():
            try:
                data = sock.recv(RECV_CHUNK)
            except (socket.timeout, TimeoutError):
                continue
            except OSError as exc:
                reason = f"socket error: {exc}"
                break
            if not data:
                break
            now = time.monotonic()
            try:
                frames = _decode_frames(decoder, data)
            except ProtocolError as exc:  # framing broken: cannot find the next message
                self.inbox.put(InboundEvent("invalid", conn_id, error=exc, size=len(data),
                                            received_at=now))
                reason = f"framing error: {exc.code}"
                break
            for item, size, decode_s in frames:
                if isinstance(item, ProtocolError):
                    self.inbox.put(InboundEvent("invalid", conn_id, error=item, size=size,
                                                decode_s=decode_s, received_at=now))
                else:
                    self.inbox.put(InboundEvent("message", conn_id, message=item, size=size,
                                                decode_s=decode_s, received_at=now))
        self.close_connection(conn_id)
        self.inbox.put(InboundEvent("closed", conn_id, error=ProtocolError("CLOSED", reason),
                                    received_at=time.monotonic()))

    def send(self, conn_id: int, message: Message) -> tuple[int, float]:
        """Encode and send (owner thread only). Returns (bytes, encode seconds).

        Raises ConnectionClosed if the connection is gone or the peer stopped
        reading for longer than ``send_timeout`` (backpressure).
        """
        with self._lock:
            sock = self._sockets.get(conn_id)
        if sock is None:
            raise ConnectionClosed(f"connection {conn_id} is closed")
        t0 = time.perf_counter()
        frame = encode(message, self.max_bytes)
        encode_s = time.perf_counter() - t0
        try:
            sock.settimeout(self.send_timeout)
            sock.sendall(frame)
        except OSError as exc:
            self.close_connection(conn_id)
            raise ConnectionClosed(str(exc)) from None
        finally:
            try:
                sock.settimeout(self.poll_interval)
            except OSError:
                pass
        return len(frame), encode_s

    def close_connection(self, conn_id: int) -> None:
        with self._lock:
            sock = self._sockets.pop(conn_id, None)
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            sock.close()

    def stop(self, join_timeout: float = 2.0) -> None:
        self._stopping.set()
        if self._listener is not None:
            self._listener.close()
        with self._lock:
            ids = list(self._sockets)
        for conn_id in ids:
            self.close_connection(conn_id)
        deadline = time.monotonic() + join_timeout
        for thread in self._threads:
            thread.join(max(0.0, deadline - time.monotonic()))

    def alive_threads(self) -> list[str]:
        return [t.name for t in self._threads if t.is_alive()]
