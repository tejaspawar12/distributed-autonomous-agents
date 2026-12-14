"""Application-level protocol: framing, message envelope and validation.

Layers (bottom to top)
----------------------
* TCP (transport protocol): a reliable, ordered stream of bytes between two
  sockets. It has no notion of "messages": one send() may arrive in several
  recv() calls, and several sends may arrive in one.
* Framing (message boundaries): every message is a 4-byte unsigned big-endian
  length followed by exactly that many payload bytes. ``FrameDecoder`` turns
  an arbitrary sequence of byte chunks back into whole frames.
* JSON (serialization format): each frame's bytes are UTF-8 JSON. JSON is
  only data; unlike pickle, decoding it can never execute code.
* This protocol (application protocol): the JSON must be an object with the
  envelope below, a known ``message_type`` and a valid payload for that type.

Envelope (every message)
------------------------
protocol_version  int, must equal PROTOCOL_VERSION
message_id        str, unique per sender (used for duplicate detection)
message_type      one of MessageType
sender_id         "SERVER" or a registered agent id
recipient_id      "SERVER" or an agent id
tick_id           int or null (simulation tick the message refers to)
environment_version  int or null (environment version it was computed for)
correlation_id    str or null (message_id of the request being answered)
payload           object, validated per message type
"""

from __future__ import annotations

import itertools
import json
import re
import struct
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

PROTOCOL_VERSION = 1
HEADER = struct.Struct("!I")  # 4-byte unsigned big-endian length prefix
MAX_MESSAGE_BYTES = 1 << 20  # 1 MiB; a 100x100 snapshot is about 100 kB
SERVER_ID = "SERVER"
_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,32}$")
MAX_COORD = 10_000  # sanity bound; real bounds are checked by the server


class ProtocolError(ValueError):
    """A message violates framing or the protocol. ``code`` is machine-readable."""

    def __init__(self, code: str, detail: str) -> None:
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail


class MessageType(Enum):
    # connection lifecycle
    REGISTER = "REGISTER"
    REGISTER_ACK = "REGISTER_ACK"
    ERROR = "ERROR"
    DISCONNECT = "DISCONNECT"
    SHUTDOWN = "SHUTDOWN"
    # environment and planning
    ENVIRONMENT_SNAPSHOT = "ENVIRONMENT_SNAPSHOT"
    PLAN_REQUEST = "PLAN_REQUEST"
    PLAN_RESULT = "PLAN_RESULT"
    # simulation tick
    TICK_REQUEST = "TICK_REQUEST"
    MOVE_PROPOSAL = "MOVE_PROPOSAL"
    TICK_RESULT = "TICK_RESULT"
    # informational agent-to-agent messages (routed by the server)
    AGENT_MESSAGE = "AGENT_MESSAGE"
    MESSAGE_ACK = "MESSAGE_ACK"
    # connection health
    HEARTBEAT = "HEARTBEAT"
    HEARTBEAT_ACK = "HEARTBEAT_ACK"


T = MessageType
# Who may send each type. The server rejects agent messages of server-only types.
AGENT_SENDABLE = frozenset({
    T.REGISTER, T.ERROR, T.DISCONNECT, T.PLAN_RESULT, T.MOVE_PROPOSAL,
    T.AGENT_MESSAGE, T.MESSAGE_ACK, T.HEARTBEAT_ACK,
})
SERVER_SENDABLE = frozenset({
    T.REGISTER_ACK, T.ERROR, T.SHUTDOWN, T.ENVIRONMENT_SNAPSHOT, T.PLAN_REQUEST,
    T.TICK_REQUEST, T.TICK_RESULT, T.HEARTBEAT,
    T.AGENT_MESSAGE, T.MESSAGE_ACK,  # forwarded on behalf of another agent
})
TICK_OUTCOMES = frozenset({"MOVED", "REJECTED", "NO_PROPOSAL", "STALE", "IDLE"})
AGENT_MESSAGE_KINDS = frozenset({"position", "destination", "intention", "status"})


@dataclass(frozen=True)
class Message:
    message_type: MessageType
    sender_id: str
    recipient_id: str
    payload: dict = field(default_factory=dict)
    message_id: str = ""
    tick_id: int | None = None
    environment_version: int | None = None
    correlation_id: str | None = None
    protocol_version: int = PROTOCOL_VERSION

    def to_dict(self) -> dict:
        return {
            "protocol_version": self.protocol_version,
            "message_id": self.message_id,
            "message_type": self.message_type.value,
            "sender_id": self.sender_id,
            "recipient_id": self.recipient_id,
            "tick_id": self.tick_id,
            "environment_version": self.environment_version,
            "correlation_id": self.correlation_id,
            "payload": self.payload,
        }


class MessageFactory:
    """Creates messages with unique, readable ids: '<sender>-<counter>'."""

    def __init__(self, sender_id: str) -> None:
        self.sender_id = sender_id
        self._counter = itertools.count(1)

    def make(self, message_type: MessageType, recipient_id: str, payload: dict | None = None,
             *, tick_id: int | None = None, environment_version: int | None = None,
             correlation_id: str | None = None, sender_id: str | None = None) -> Message:
        return Message(
            message_type=message_type,
            sender_id=sender_id or self.sender_id,
            recipient_id=recipient_id,
            payload=payload or {},
            message_id=f"{self.sender_id}-{next(self._counter)}",
            tick_id=tick_id,
            environment_version=environment_version,
            correlation_id=correlation_id,
        )


# --------------------------------------------------------------------------- #
# Framing
# --------------------------------------------------------------------------- #
def encode(message: Message, max_bytes: int = MAX_MESSAGE_BYTES) -> bytes:
    """Message -> length-prefixed UTF-8 JSON frame."""
    body = json.dumps(message.to_dict(), separators=(",", ":")).encode("utf-8")
    if len(body) > max_bytes:
        raise ProtocolError("OVERSIZED", f"{len(body)} bytes > limit {max_bytes}")
    return HEADER.pack(len(body)) + body


class FrameDecoder:
    """Reassembles frames from arbitrary chunks of a TCP byte stream.

    ``feed()`` accepts any number of bytes (a partial header, a partial
    payload, several frames at once) and returns every frame completed so far.
    An oversized length is rejected as soon as the header arrives, before any
    payload is buffered, so a peer cannot make us allocate unbounded memory.
    """

    def __init__(self, max_bytes: int = MAX_MESSAGE_BYTES) -> None:
        self.max_bytes = max_bytes
        self._buffer = bytearray()

    def feed(self, data: bytes) -> list[bytes]:
        self._buffer.extend(data)
        frames = []
        while len(self._buffer) >= HEADER.size:
            (length,) = HEADER.unpack_from(self._buffer)
            if length > self.max_bytes:
                raise ProtocolError("OVERSIZED", f"frame of {length} bytes > limit {self.max_bytes}")
            end = HEADER.size + length
            if len(self._buffer) < end:
                break  # wait for the rest of the payload
            frames.append(bytes(self._buffer[HEADER.size:end]))
            del self._buffer[:end]
        return frames

    @property
    def buffered(self) -> int:
        return len(self._buffer)


# --------------------------------------------------------------------------- #
# Decoding and validation
# --------------------------------------------------------------------------- #
def decode(frame: bytes) -> Message:
    """Frame payload bytes -> validated Message. Raises ProtocolError."""
    try:
        text = frame.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ProtocolError("INVALID_ENCODING", str(exc)) from None
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ProtocolError("INVALID_JSON", str(exc)) from None
    if not isinstance(data, dict):
        raise ProtocolError("INVALID_ENVELOPE", "message must be a JSON object")

    version = data.get("protocol_version")
    if version != PROTOCOL_VERSION:
        raise ProtocolError("UNSUPPORTED_VERSION", f"protocol_version {version!r}")
    try:
        message_type = MessageType(data.get("message_type"))
    except ValueError:
        raise ProtocolError("UNKNOWN_TYPE", f"message_type {data.get('message_type')!r}") from None

    expected = {"protocol_version", "message_id", "message_type", "sender_id", "recipient_id",
                "tick_id", "environment_version", "correlation_id", "payload"}
    if set(data) != expected:
        raise ProtocolError("INVALID_ENVELOPE", f"fields must be exactly {sorted(expected)}")
    _require(_is_id_or_text(data["message_id"], 64), "message_id")
    _require(_is_id(data["sender_id"]), "sender_id")
    _require(_is_id(data["recipient_id"]), "recipient_id")
    for name in ("tick_id", "environment_version"):
        _require(data[name] is None or _is_nonneg_int(data[name]), name)
    _require(data["correlation_id"] is None or _is_id_or_text(data["correlation_id"], 64),
             "correlation_id")
    _require(isinstance(data["payload"], dict), "payload")

    message = Message(
        message_type=message_type,
        sender_id=data["sender_id"],
        recipient_id=data["recipient_id"],
        payload=data["payload"],
        message_id=data["message_id"],
        tick_id=data["tick_id"],
        environment_version=data["environment_version"],
        correlation_id=data["correlation_id"],
    )
    _validate_payload(message)
    return message


def _require(condition: bool, name: str) -> None:
    if not condition:
        raise ProtocolError("INVALID_FIELD", f"invalid {name}")


def _is_id(value: Any) -> bool:
    return isinstance(value, str) and bool(_ID_RE.match(value))


def _is_id_or_text(value: Any, max_len: int) -> bool:
    return isinstance(value, str) and 0 < len(value) <= max_len and value.isprintable()


def _is_nonneg_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and value >= 0


def is_position(value: Any) -> bool:
    return (isinstance(value, list) and len(value) == 2
            and all(_is_nonneg_int(v) and v < MAX_COORD for v in value))


def to_position(value: list) -> tuple[int, int]:
    return (value[0], value[1])


def _validate_payload(m: Message) -> None:
    p = m.payload
    t = m.message_type

    def need(name: str, check) -> None:
        _require(name in p and check(p[name]), f"payload.{name}")

    def only(*names: str) -> None:
        extra = set(p) - set(names)
        _require(not extra, f"payload fields {sorted(extra)}")

    if t is T.REGISTER:
        only("pid", "algorithm")
        need("pid", _is_nonneg_int)
        need("algorithm", lambda v: isinstance(v, str) and len(v) <= 16)
    elif t is T.REGISTER_ACK:
        only("server_pid", "tick")
        need("server_pid", _is_nonneg_int)
        need("tick", _is_nonneg_int)
    elif t is T.ERROR:
        only("code", "detail")
        need("code", lambda v: isinstance(v, str) and len(v) <= 40)
        need("detail", lambda v: isinstance(v, str) and len(v) <= 500)
    elif t in (T.DISCONNECT, T.SHUTDOWN):
        only("reason")
        need("reason", lambda v: isinstance(v, str) and len(v) <= 200)
    elif t is T.ENVIRONMENT_SNAPSHOT:
        only("rows", "cols", "obstacles", "position", "goal", "algorithm")
        need("rows", _is_nonneg_int)
        need("cols", _is_nonneg_int)
        need("obstacles", lambda v: isinstance(v, list) and all(is_position(c) for c in v))
        need("position", is_position)
        _require("goal" in p and (p["goal"] is None or is_position(p["goal"])), "payload.goal")
        need("algorithm", lambda v: isinstance(v, str) and len(v) <= 16)
        _require(m.environment_version is not None, "environment_version")
    elif t is T.PLAN_REQUEST:
        only()
        _require(m.environment_version is not None, "environment_version")
    elif t is T.PLAN_RESULT:
        only("found", "path", "planning_ms", "nodes_explored")
        need("found", lambda v: isinstance(v, bool))
        need("path", lambda v: isinstance(v, list) and all(is_position(c) for c in v))
        need("planning_ms", _is_number)
        need("nodes_explored", _is_nonneg_int)
        _require(m.environment_version is not None, "environment_version")
    elif t is T.TICK_REQUEST:
        only()
        _require(m.tick_id is not None and m.environment_version is not None, "tick/version")
    elif t is T.MOVE_PROPOSAL:
        only("target")
        _require("target" in p and (p["target"] is None or is_position(p["target"])), "payload.target")
        _require(m.tick_id is not None and m.environment_version is not None, "tick/version")
    elif t is T.TICK_RESULT:
        only("outcome", "position", "reason", "state")
        need("outcome", lambda v: v in TICK_OUTCOMES)
        need("position", is_position)
        _require("reason" in p and (p["reason"] is None or isinstance(p["reason"], str)), "payload.reason")
        need("state", lambda v: isinstance(v, str) and len(v) <= 20)
        _require(m.tick_id is not None, "tick_id")
    elif t is T.AGENT_MESSAGE:
        only("kind", "data")
        need("kind", lambda v: v in AGENT_MESSAGE_KINDS)
        need("data", lambda v: isinstance(v, dict) and len(json.dumps(v)) <= 1000)
    elif t is T.MESSAGE_ACK:
        only()
        _require(m.correlation_id is not None, "correlation_id")
    elif t is T.HEARTBEAT:
        only("seq")
        need("seq", _is_nonneg_int)
    elif t is T.HEARTBEAT_ACK:
        only("seq")
        need("seq", _is_nonneg_int)
        _require(m.correlation_id is not None, "correlation_id")
