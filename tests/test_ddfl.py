import unittest
from types import SimpleNamespace

import numpy as np
import torch

import ddfl


class ProtocolTests(unittest.TestCase):
    def test_first_round_strict_threshold_and_later_admission(self):
        counts = np.array([[1, 0], [2, 1], [3, 2]])
        config = (0.5, 0.5)
        self.assertEqual(ddfl.eligible(counts, 0, config).tolist(), [0, 1, 2])
        self.assertEqual(ddfl.eligible(counts, 1, config).tolist(), [2])
        self.assertEqual(ddfl.eligible(counts, 4, config).tolist(), [0, 1, 2])

    def test_any_class_can_qualify(self):
        counts = np.array([[1, 1], [99, 0], [100, 0]])
        self.assertEqual(ddfl.eligible(counts, 1, (0.1, 0.4)).tolist(), [0])

    def test_adaptive_access(self):
        class Script:
            draws = iter([[0.1, 0.2, 0.7], [0.7, 0.8, 0.9], [0.8, 0.1, 0.7],
                          [0.45, 0.8], [0.99]])

            def random(self, n):
                draw = np.array(next(self.draws))
                assert n == len(draw)
                return draw

        self.assertEqual(ddfl.broadcast([2, 4, 6], Script()), ([4, 2, 6], 1, 1))
        self.assertEqual(ddfl.broadcast([], Script()), ([], 0, 0))

    def test_fixed_probability_matches_equation_nine(self):
        rng = np.random.default_rng(10)
        waits = []
        for _ in range(3000):
            order, idle, collisions = ddfl.broadcast([0, 1], rng, adaptive=False)
            self.assertEqual(sorted(order), [0, 1])
            waits.append(2 + idle + collisions)
        self.assertAlmostEqual(np.mean(waits), 4.0, delta=0.15)

    def test_aggregation_uses_whole_dataset(self):
        initial = torch.tensor([4.0])
        updated = ddfl.aggregate(initial, {0: torch.tensor([8.0])}, [0], np.array([1, 3]))
        self.assertEqual(updated.item(), 6.0)
        self.assertEqual(initial.item(), 4.0)

    def test_partition_sizes_disjoint_and_label_limits(self):
        for name in ("mnist", "cifar10"):
            sizes = 1 + np.arange(100) * ddfl.PROFILES[name][0]
            labels = np.arange(60000 if name == "mnist" else 50000) % 10
            for split in ("iid", "noniid"):
                parts = ddfl.partition(labels, sizes, split, np.random.default_rng(10))
                self.assertEqual(list(map(len, parts)), sizes.tolist())
                self.assertEqual(len(np.unique(np.concatenate(parts))), sizes.sum())
                if split == "noniid":
                    self.assertEqual([len(set(labels[p])) for p in parts], [1] + [2] * 99)

    def test_one_epoch_on_all_input_shapes(self):
        for name, shape in (("mnist", (1, 28, 28)), ("cifar10", (3, 32, 32))):
            model = ddfl.make_model(name)
            start = ddfl.weights(model)
            data = torch.ones(3, *shape), torch.tensor([1, 2, 3])
            change = ddfl.train_one(model, start, data, np.arange(3), 2, 0.001)
            self.assertGreater(change.norm().item(), 0)
            torch.testing.assert_close(start + change, ddfl.weights(model))

    def test_matched_runs(self):
        args = SimpleNamespace(dataset="synthetic", seed=0, batch=64, rounds=2,
                               split="noniid", lr=0.001, access="adaptive", threshold=0.01)
        sizes = 1 + np.arange(8) * 10
        data = ddfl.load_data(args.dataset, None, False, int(sizes.sum()), args.seed)
        parts = ddfl.partition(data[0][1].numpy(), sizes, args.split, np.random.default_rng(0))

        def run(method):
            return list(ddfl.simulate(args, method, data, parts))

        results = {m: run(m) for m in ddfl.METHODS}
        self.assertEqual(results["ddfl"], run("ddfl"))
        self.assertEqual(results["ddfl"][0]["global_loss"], results["fedavg"][0]["global_loss"])
        self.assertEqual(results["ds25"][1]["senders"], 2)
        self.assertEqual(results["rs50"][1]["senders"], 4)
        for history in results.values():
            self.assertTrue(np.isfinite(history[-1]["global_loss"]))
            self.assertGreaterEqual(history[1]["elapsed_slots"], history[0]["elapsed_slots"])


if __name__ == "__main__":
    unittest.main()
