"""Tests for scheduling policies (pure functions)."""

import unittest

from gridworld.scheduling import SchedulingPolicy, priority_order


class TestPriorityOrder(unittest.TestCase):
    IDS = ["A1", "A2", "A3", "A4"]

    def test_fixed_is_registration_order_every_tick(self) -> None:
        for tick in range(10):
            self.assertEqual(priority_order(self.IDS, tick, SchedulingPolicy.FIXED), self.IDS)

    def test_round_robin_rotates_by_one_per_tick(self) -> None:
        rr = SchedulingPolicy.ROUND_ROBIN
        self.assertEqual(priority_order(self.IDS, 0, rr), ["A1", "A2", "A3", "A4"])
        self.assertEqual(priority_order(self.IDS, 1, rr), ["A2", "A3", "A4", "A1"])
        self.assertEqual(priority_order(self.IDS, 3, rr), ["A4", "A1", "A2", "A3"])
        self.assertEqual(priority_order(self.IDS, 4, rr), self.IDS)  # wraps around

    def test_round_robin_gives_everyone_top_priority(self) -> None:
        firsts = [priority_order(self.IDS, t, SchedulingPolicy.ROUND_ROBIN)[0] for t in range(4)]
        self.assertEqual(sorted(firsts), self.IDS)

    def test_every_order_is_a_permutation(self) -> None:
        for policy in SchedulingPolicy:
            for tick in range(7):
                self.assertEqual(sorted(priority_order(self.IDS, tick, policy)), self.IDS)

    def test_edge_cases_and_purity(self) -> None:
        for policy in SchedulingPolicy:
            self.assertEqual(priority_order([], 5, policy), [])
            self.assertEqual(priority_order(["A1"], 5, policy), ["A1"])
        ids = list(self.IDS)
        priority_order(ids, 2, SchedulingPolicy.ROUND_ROBIN)
        self.assertEqual(ids, self.IDS)  # input not mutated
        self.assertEqual(
            priority_order(self.IDS, 2, SchedulingPolicy.ROUND_ROBIN),
            priority_order(self.IDS, 2, SchedulingPolicy.ROUND_ROBIN),
        )


if __name__ == "__main__":
    unittest.main()
