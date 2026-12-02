"""The replay fast path must retain the canonical JSON comparison semantics."""
from copy import deepcopy
import random
import unittest

from selfplay.orderbook_selfplay_v5.experiment import _same, _identical_json_tree
from selfplay.orderbook_selfplay_v5.schedule import canonical


class JsonEqualityTests(unittest.TestCase):
    def check_pair(self, left, right):
        try:
            equal = canonical(left) == canonical(right)
        except (ValueError, TypeError, OverflowError, RecursionError) as error:
            with self.assertRaises(type(error)):
                _same(left, right, "different")
            return
        if equal:
            _same(left, right, "different")
        else:
            with self.assertRaisesRegex(ValueError, "different"):
                _same(left, right, "different")

    def test_number_types_signed_zero_and_invalid_values(self):
        for left, right in ((True, 1), (1, 1.0), (-0.0, 0.0),
                            (float("nan"), float("nan")), (float("inf"), float("inf")),
                            (10**5000, 10**5000), ({(1, 2): 3}, {(1, 2): 3}),
                            (set(), set()), (b"raw", b"raw")):
            self.check_pair(left, right)

    def test_persisted_keys_container_normalization_and_collisions(self):
        for left, right in (({0: [1, 2]}, {"0": [1, 2]}),
                            ({"b": 1, "a": 2}, {"a": 2, "b": 1}),
                            ({None: 3, False: 4}, {"null": 3, "false": 4}),
                            ([1, (2, 3)], (1, [2, 3])),
                            ({1: "first", "1": "last"}, {"1": "last"}),
                            ({"1": "first", 1: "last"}, {"1": "last"}),
                            ({1.5: 2}, {"1.5": 2}),
                            ({1: 2, 10: 3, 2: 4}, {"2": 4, "10": 3, "1": 2})):
            self.check_pair(left, right)

    def test_cycles_and_deep_values_keep_codec_behavior(self):
        cyclic = []; cyclic.append(cyclic)
        self.check_pair(cyclic, cyclic)
        left = 0
        for _ in range(120):
            left = [left]
        self.assertFalse(_identical_json_tree(left, deepcopy(left)))
        self.check_pair(left, deepcopy(left))

    def test_seeded_trees_match_canonical_oracle(self):
        rng = random.Random(57411)
        atoms = [None, False, True, 0, -1, 2**60, 0.0, -0.0, 0.1, "", "\u00e9", "\ud800"]
        def tree(depth):
            if not depth or rng.randrange(3) == 0:
                return rng.choice(atoms)
            if rng.randrange(2):
                return [tree(depth-1) for _ in range(rng.randrange(5))]
            return {rng.choice(["key", "2", "10", 0, 1, 10, None]): tree(depth-1)
                    for _ in range(rng.randrange(5))}
        for _ in range(1000):
            left = tree(4)
            right = deepcopy(left)
            self.check_pair(left, right)
            self.check_pair(left, tree(4))
        self.assertTrue(_identical_json_tree({"rows": [[1, "x", 0.5]]}, {"rows": [[1, "x", 0.5]]}))


if __name__ == "__main__":
    unittest.main()
