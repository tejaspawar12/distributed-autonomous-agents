"""Protocol tests: framing, JSON encoding, envelope and payload validation."""

import json
import unittest

from gridworld.communication.protocol import (
    HEADER,
    MAX_MESSAGE_BYTES,
    PROTOCOL_VERSION,
    FrameDecoder,
    Message,
    MessageFactory,
    MessageType,
    ProtocolError,
    decode,
    encode,
)

T = MessageType


def proposal(target=(1, 2), **kw) -> Message:
    return MessageFactory("A1").make(T.MOVE_PROPOSAL, "SERVER", {"target": list(target) if target else None},
                                     tick_id=kw.get("tick_id", 3), environment_version=kw.get("env", 0))


def frame_of(data: dict) -> bytes:
    body = json.dumps(data).encode()
    return HEADER.pack(len(body)) + body


class TestEncoding(unittest.TestCase):
    def test_round_trip(self) -> None:
        m = proposal()
        frame = encode(m)
        self.assertEqual(HEADER.unpack(frame[:4])[0], len(frame) - 4)
        self.assertEqual(decode(frame[4:]), m)

    def test_message_ids_unique_and_readable(self) -> None:
        f = MessageFactory("A7")
        ids = [f.make(T.HEARTBEAT_ACK, "SERVER", {"seq": 1}, correlation_id="x").message_id for _ in range(3)]
        self.assertEqual(ids, ["A7-1", "A7-2", "A7-3"])

    def test_encode_refuses_oversized(self) -> None:
        m = MessageFactory("SERVER").make(T.ERROR, "A1", {"code": "X", "detail": "y" * 400})
        with self.assertRaises(ProtocolError) as ctx:
            encode(m, max_bytes=100)
        self.assertEqual(ctx.exception.code, "OVERSIZED")


class TestFraming(unittest.TestCase):
    def test_byte_by_byte(self) -> None:
        frame = encode(proposal())
        decoder = FrameDecoder()
        out = []
        for i in range(len(frame)):
            out += decoder.feed(frame[i:i + 1])  # partial header, then partial payload
        self.assertEqual(len(out), 1)
        self.assertEqual(decode(out[0]), proposal())
        self.assertEqual(decoder.buffered, 0)

    def test_many_messages_in_one_read(self) -> None:
        f = MessageFactory("A1")
        messages = [f.make(T.HEARTBEAT_ACK, "SERVER", {"seq": i}, correlation_id="c") for i in range(5)]
        blob = b"".join(encode(m) for m in messages)
        frames = FrameDecoder().feed(blob)
        self.assertEqual([decode(fr) for fr in frames], messages)

    def test_split_across_reads_at_every_position(self) -> None:
        blob = encode(proposal()) + encode(proposal(target=(4, 4)))
        for cut in range(len(blob) + 1):
            decoder = FrameDecoder()
            frames = decoder.feed(blob[:cut]) + decoder.feed(blob[cut:])
            self.assertEqual(len(frames), 2, f"cut at {cut}")

    def test_oversized_header_rejected_before_payload(self) -> None:
        decoder = FrameDecoder(max_bytes=1000)
        with self.assertRaises(ProtocolError) as ctx:
            decoder.feed(HEADER.pack(1001))
        self.assertEqual(ctx.exception.code, "OVERSIZED")
        self.assertEqual(MAX_MESSAGE_BYTES, 1 << 20)


class TestValidation(unittest.TestCase):
    def assertRejects(self, body: bytes, code: str) -> None:
        with self.assertRaises(ProtocolError) as ctx:
            decode(body)
        self.assertEqual(ctx.exception.code, code)

    def base(self, **overrides) -> dict:
        d = proposal().to_dict()
        d.update(overrides)
        return d

    def test_invalid_json_and_encoding(self) -> None:
        self.assertRejects(b"{not json", "INVALID_JSON")
        self.assertRejects(b"\xff\xfe\x00", "INVALID_ENCODING")
        self.assertRejects(b"[1, 2]", "INVALID_ENVELOPE")

    def test_version_and_type(self) -> None:
        self.assertRejects(json.dumps(self.base(protocol_version=2)).encode(), "UNSUPPORTED_VERSION")
        self.assertRejects(json.dumps(self.base(message_type="TELEPORT")).encode(), "UNKNOWN_TYPE")
        self.assertEqual(PROTOCOL_VERSION, 1)

    def test_envelope_fields(self) -> None:
        d = self.base()
        del d["correlation_id"]
        self.assertRejects(json.dumps(d).encode(), "INVALID_ENVELOPE")
        self.assertRejects(json.dumps({**self.base(), "extra": 1}).encode(), "INVALID_ENVELOPE")
        for field, value in [("sender_id", "bad id!"), ("sender_id", 5), ("recipient_id", ""),
                             ("tick_id", -1), ("tick_id", "3"), ("tick_id", True),
                             ("environment_version", 1.5), ("payload", []), ("message_id", "")]:
            with self.subTest(field=field, value=value):
                self.assertRejects(json.dumps(self.base(**{field: value})).encode(), "INVALID_FIELD")

    def test_payload_validation(self) -> None:
        bad_targets = [[1], [1, 2, 3], [-1, 0], [1.5, 2], ["1", 2], [True, 0], [10_000, 0], "1,2"]
        for target in bad_targets:
            with self.subTest(target=target):
                self.assertRejects(json.dumps(self.base(payload={"target": target})).encode(), "INVALID_FIELD")
        self.assertRejects(json.dumps(self.base(payload={"target": [1, 1], "x": 1})).encode(), "INVALID_FIELD")
        self.assertRejects(json.dumps(self.base(tick_id=None)).encode(), "INVALID_FIELD")
        ok = decode(json.dumps(self.base(payload={"target": None})).encode())
        self.assertIsNone(ok.payload["target"])

    def test_every_type_has_a_valid_example(self) -> None:
        f = MessageFactory("A1")
        examples = [
            f.make(T.REGISTER, "SERVER", {"pid": 1, "algorithm": "A*"}),
            f.make(T.REGISTER_ACK, "A1", {"server_pid": 2, "tick": 0}),
            f.make(T.ERROR, "A1", {"code": "X", "detail": "d"}),
            f.make(T.DISCONNECT, "SERVER", {"reason": "bye"}),
            f.make(T.SHUTDOWN, "A1", {"reason": "bye"}),
            f.make(T.ENVIRONMENT_SNAPSHOT, "A1", {"rows": 3, "cols": 3, "obstacles": [[1, 1]],
                                                   "position": [0, 0], "goal": None, "algorithm": "BFS"},
                   environment_version=4),
            f.make(T.PLAN_REQUEST, "A1", {}, environment_version=4),
            f.make(T.PLAN_RESULT, "SERVER", {"found": True, "path": [[0, 0], [0, 1]], "planning_ms": 0.2,
                                              "nodes_explored": 3}, environment_version=4),
            f.make(T.TICK_REQUEST, "A1", {}, tick_id=1, environment_version=4),
            proposal(),
            f.make(T.TICK_RESULT, "A1", {"outcome": "MOVED", "position": [0, 1], "reason": None,
                                          "state": "Moving"}, tick_id=1),
            f.make(T.AGENT_MESSAGE, "A2", {"kind": "intention", "data": {"next": [0, 1]}}),
            f.make(T.MESSAGE_ACK, "A2", {}, correlation_id="A2-5"),
            f.make(T.HEARTBEAT, "A1", {"seq": 3}),
            f.make(T.HEARTBEAT_ACK, "SERVER", {"seq": 3}, correlation_id="SERVER-9"),
        ]
        self.assertEqual({m.message_type for m in examples}, set(MessageType))
        for m in examples:
            with self.subTest(m.message_type):
                self.assertEqual(decode(encode(m)[4:]), m)

    def test_missing_required_context(self) -> None:
        f = MessageFactory("A1")
        for m in [f.make(T.PLAN_REQUEST, "A1", {}),  # no environment_version
                  f.make(T.MESSAGE_ACK, "A2", {}),  # no correlation_id
                  f.make(T.AGENT_MESSAGE, "A2", {"kind": "gossip", "data": {}}),  # unknown kind
                  f.make(T.TICK_RESULT, "A1", {"outcome": "TELEPORTED", "position": [0, 0],
                                               "reason": None, "state": "x"}, tick_id=1)]:
            with self.subTest(m.message_type):
                self.assertRejects(encode(m)[4:], "INVALID_FIELD")


if __name__ == "__main__":
    unittest.main()
