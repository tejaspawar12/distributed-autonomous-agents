"""Transport tests with real localhost sockets on ephemeral ports."""

import queue
import socket
import unittest

from gridworld.communication.protocol import HEADER, MessageFactory, MessageType
from gridworld.communication.transport import ConnectionClosed, TcpServer, connect

T = MessageType


def next_event(server: TcpServer, kind: str, timeout: float = 3.0):
    """Wait (bounded) for the next event of a given kind."""
    while True:
        event = server.inbox.get(timeout=timeout)
        if event.kind == kind:
            return event


class TestTcpServer(unittest.TestCase):
    def setUp(self) -> None:
        self.server = TcpServer(port=0, poll_interval=0.05)
        self.host, self.port = self.server.start()
        self.clients = []

    def tearDown(self) -> None:
        for c in self.clients:
            c.close()
        self.server.stop()
        self.assertEqual(self.server.alive_threads(), [])  # every thread joined

    def client(self):
        c = connect(self.host, self.port)
        self.clients.append(c)
        return c

    def test_binds_to_localhost_on_ephemeral_port(self) -> None:
        self.assertEqual(self.host, "127.0.0.1")
        self.assertGreater(self.port, 0)

    def test_request_response(self) -> None:
        c = self.client()
        conn_id = next_event(self.server, "connected").conn_id
        sent = MessageFactory("A1").make(T.HEARTBEAT_ACK, "SERVER", {"seq": 1}, correlation_id="S-1")
        c.send(sent)
        event = next_event(self.server, "message")
        self.assertEqual((event.conn_id, event.message), (conn_id, sent))
        self.assertGreater(event.size, 4)
        reply = MessageFactory("SERVER").make(T.HEARTBEAT, "A1", {"seq": 2})
        self.server.send(conn_id, reply)
        got = []
        while not got:
            got = c.receive(timeout=2)
        self.assertEqual(got, [reply])

    def test_multiple_simultaneous_connections(self) -> None:
        clients = [self.client() for _ in range(5)]
        ids = {next_event(self.server, "connected").conn_id for _ in clients}
        self.assertEqual(len(ids), 5)
        for i, c in enumerate(clients):
            c.send(MessageFactory(f"A{i}").make(T.HEARTBEAT_ACK, "SERVER", {"seq": i}, correlation_id="x"))
        senders = {next_event(self.server, "message").message.sender_id for _ in clients}
        self.assertEqual(senders, {f"A{i}" for i in range(5)})

    def test_invalid_message_does_not_close_connection(self) -> None:
        c = self.client()
        next_event(self.server, "connected")
        c.send_raw(HEADER.pack(8) + b"not json")
        self.assertEqual(next_event(self.server, "invalid").error.code, "INVALID_JSON")
        c.send(MessageFactory("A1").make(T.HEARTBEAT_ACK, "SERVER", {"seq": 1}, correlation_id="x"))
        self.assertEqual(next_event(self.server, "message").message.sender_id, "A1")

    def test_oversized_frame_closes_only_that_connection(self) -> None:
        bad, good = self.client(), self.client()
        next_event(self.server, "connected")
        next_event(self.server, "connected")
        bad.send_raw(HEADER.pack(1 << 30))
        self.assertEqual(next_event(self.server, "invalid").error.code, "OVERSIZED")
        next_event(self.server, "closed")
        good.send(MessageFactory("A2").make(T.HEARTBEAT_ACK, "SERVER", {"seq": 1}, correlation_id="x"))
        self.assertEqual(next_event(self.server, "message").message.sender_id, "A2")

    def test_graceful_and_unexpected_disconnect(self) -> None:
        c1 = connect(self.host, self.port)
        next_event(self.server, "connected")
        c1.close()  # graceful close
        self.assertEqual(next_event(self.server, "closed").error.code, "CLOSED")
        raw = socket.create_connection((self.host, self.port))
        next_event(self.server, "connected")
        raw.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, b"\x01\x00\x00\x00\x00\x00\x00\x00")
        raw.close()  # abortive close (RST)
        next_event(self.server, "closed")

    def test_send_to_closed_connection_raises(self) -> None:
        c = connect(self.host, self.port)
        conn_id = next_event(self.server, "connected").conn_id
        c.close()
        next_event(self.server, "closed")
        with self.assertRaises(ConnectionClosed):
            self.server.send(conn_id, MessageFactory("SERVER").make(T.HEARTBEAT, "A1", {"seq": 1}))

    def test_receive_timeout_is_bounded(self) -> None:
        c = self.client()
        next_event(self.server, "connected")
        self.assertEqual(c.receive(timeout=0.05), [])  # nothing arrives: returns, never hangs

    def test_shutdown_closes_clients(self) -> None:
        c = self.client()
        next_event(self.server, "connected")
        self.server.stop()
        with self.assertRaises(ConnectionClosed):
            for _ in range(20):
                c.receive(timeout=0.1)
        with self.assertRaises(queue.Empty):
            while True:
                if self.server.inbox.get(timeout=0.2).kind == "connected":
                    self.fail("no new connections after stop")


if __name__ == "__main__":
    unittest.main()
