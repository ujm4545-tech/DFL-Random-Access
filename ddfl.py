"""CPU simulator for data-driven decentralized FL over a slotted channel."""

import argparse
import csv
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import parameters_to_vector, vector_to_parameters


# Dataset size increment, samples per slot, then (c1, c2) from Section IV.
PROFILES = {
    "mnist": (10, 250, {"iid": (0.0015, 0.45), "noniid": (0.0006, 0.12)}),
    "cifar10": (9, 100, {"iid": (0.001, 0.45), "noniid": (0.005, 0.3)}),
}
PROFILES["synthetic"] = PROFILES["mnist"]
METHODS = ("ddfl", "fedavg", "ds50", "ds25", "rs50", "rs25",
           "event", "committee", "gossip")


def load_data(name, root, download, total, seed):
    if name == "synthetic":
        # Keep prototype noise independent of the classifier initialization.
        rng = torch.Generator().manual_seed(int(np.random.SeedSequence([seed, 4]).generate_state(1)[0]))
        prototypes = torch.randn(10, 1, 8, 8, generator=rng)

        def sample(n):
            y = torch.arange(n) % 10
            x = prototypes[y] + torch.randn(n, 1, 8, 8, generator=rng)
            return x, y

        return sample(2 * total), sample(500)

    from torchvision.datasets import CIFAR10, MNIST

    def load(train):
        cls = MNIST if name == "mnist" else CIFAR10
        data = cls(root=str(root), train=train, download=download)
        x = torch.as_tensor(data.data)
        x = x[:, None] if name == "mnist" else x.permute(0, 3, 1, 2)
        return x.float().div_(255), torch.as_tensor(data.targets, dtype=torch.long)

    return load(True), load(False)


def partition(labels, sizes, split, rng):
    """Assign exact sizes without reuse. The one-example device has one label."""
    if sizes.sum() > len(labels):
        raise ValueError("Requested client sizes exceed the training set")
    if split == "iid":
        return np.split(rng.permutation(len(labels))[:sizes.sum()], sizes.cumsum()[:-1])

    pools = [rng.permutation(np.flatnonzero(labels == i)) for i in np.unique(labels)]
    remaining = np.array([len(pool) for pool in pools])
    parts = [None] * len(sizes)
    for k in np.argsort(-sizes):
        chunks = []
        first = (sizes[k] + 1) // 2
        available = np.ones(len(pools), dtype=bool)
        for n in (first, sizes[k] - first):
            if n == 0:
                continue
            weights = remaining * available * (remaining >= n)
            if not weights.sum():
                raise ValueError("Insufficient distinct class pools for this split")
            label = rng.choice(len(pools), p=weights / weights.sum())
            end = remaining[label]
            chunks.append(pools[label][end-n:end])
            remaining[label] -= n
            available[label] = False
        parts[k] = np.concatenate(chunks)
    return parts


def eligible(counts, t, constants):
    """Algorithm 1 and Eq. (20), with counts exchanged during round zero."""
    if t == 0:
        return np.arange(len(counts))
    c1, c2 = constants
    threshold = counts.mean(axis=0) / (c1 * t + c2)
    return np.flatnonzero((counts > threshold).any(axis=1))


def broadcast(candidates, rng, adaptive=True):
    """Simulate independent Bernoulli attempts and one shared reception per success."""
    pending = np.array(candidates, dtype=int)
    order = []
    idle = collisions = 0
    while len(pending):
        p = 1 / (len(pending) if adaptive else len(candidates))
        attempts = np.flatnonzero(rng.random(len(pending)) < p)
        if len(attempts) == 0:
            idle += 1
        elif len(attempts) > 1:
            collisions += 1
        else:
            order.append(int(pending[attempts[0]]))
            pending = np.delete(pending, attempts[0])
    return order, idle, collisions


def gossip_slots(clients, packets, rng):
    """Serial push over a complete graph. Count repeated contacts as occupied slots."""
    p = np.arange(clients - 1, 0, -1) / (clients - 1)
    return int(rng.geometric(p, size=(packets, len(p))).sum())


def make_model(name):
    if name != "cifar10":
        return nn.Sequential(nn.Flatten(), nn.Linear(64 if name == "synthetic" else 784, 10))
    return nn.Sequential(
        nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Linear(32 * 8 * 8, 10),
    )


def weights(model):
    return parameters_to_vector(model.parameters()).detach()


def train_one(model, initial, data, indices, batch, lr):
    """One shuffled local epoch, including the last partial minibatch."""
    vector_to_parameters(initial.clone(), model.parameters())
    model.train()
    x, y = data
    for start in range(0, len(indices), batch):
        ix = indices[start:start + batch]
        model.zero_grad(set_to_none=True)
        F.cross_entropy(model(x[ix]), y[ix]).backward()
        with torch.no_grad():
            for param in model.parameters():
                param.add_(param.grad, alpha=-lr)
    return weights(model) - initial


def aggregate(initial, deltas, order, sizes):
    """Every peer applies the same broadcasts. Eq. (5) uses the full denominator."""
    result = initial.clone()
    total = int(sizes.sum())
    for k in order:
        result.add_(deltas[k], alpha=int(sizes[k]) / total)
    return result


@torch.no_grad()
def evaluate(model, state, data, indices):
    vector_to_parameters(state, model.parameters())
    model.eval()
    loss = correct = 0.0
    x, y = data
    for start in range(0, len(indices), 512):
        ix = indices[start:start + 512]
        logits = model(x[ix])
        loss += F.cross_entropy(logits, y[ix], reduction="sum").item()
        correct += (logits.argmax(1) == y[ix]).sum().item()
    return loss / len(indices), correct / len(indices)


def learners(method, sizes, counts, t, constants, rng):
    if method in ("ddfl", "gossip"):
        return eligible(counts, t, constants)
    if method.startswith(("ds", "rs")):
        n = max(1, len(sizes) * int(method[2:]) // 100)
        if method.startswith("ds"):
            return np.argsort(-sizes)[:n]
        return rng.choice(len(sizes), n, replace=False)
    return np.arange(len(sizes))


def transmitters(method, selected, deltas, initial, previous, threshold, rng):
    if method == "event":
        send = []
        for k in selected:
            local = initial + deltas[k]
            if k not in previous or torch.linalg.vector_norm(local - previous[k]) > threshold:
                send.append(k)
                previous[k] = local
        return send
    if method == "committee":
        committee = rng.choice(selected, max(1, len(selected) // 10), replace=False)
        center = torch.stack([deltas[k] for k in committee]).mean(0)
        ranked = sorted(selected, key=lambda k: torch.linalg.vector_norm(deltas[k] - center).item())
        return ranked[:max(1, len(selected) // 2)]
    return selected


def simulate(args, method, data, parts):
    train, test = data
    sizes = np.array(list(map(len, parts)))
    counts = np.stack([np.bincount(train[1][ix].numpy(), minlength=10) for ix in parts])
    _, rho, schedules = PROFILES[args.dataset]
    constants = schedules[args.split]
    train_ix = np.concatenate(parts)
    test_ix = np.arange(len(test[1]))
    torch.manual_seed(args.seed)
    model = make_model(args.dataset)
    state = weights(model)
    previous = {}
    elapsed = 0.0

    for t in range(args.rounds):
        # Independent streams keep the same local shuffles across matched runs.
        selection = np.random.default_rng([args.seed, t, 1])
        channel = np.random.default_rng([args.seed, t, 2])
        active = learners(method, sizes, counts, t, constants, selection)
        deltas = {}
        for k in active:
            rng = np.random.default_rng([args.seed, t, 3, int(k)])
            deltas[k] = train_one(model, state, train, rng.permutation(parts[k]),
                                  args.batch, args.lr)
        send = transmitters(method, active, deltas, state, previous, args.threshold, selection)
        if method == "gossip":
            order = list(send)
            slots = gossip_slots(len(parts), len(send), channel)
            idle = collisions = None
        else:
            order, idle, collisions = broadcast(send, channel, args.access == "adaptive")
            slots = idle + collisions + len(order)

        state = aggregate(state, deltas, order, sizes)
        max_steps = max((math.ceil(sizes[k] / args.batch) for k in active), default=0)
        compute = max_steps * args.batch / rho
        elapsed += compute + slots
        loss, _ = evaluate(model, state, train, train_ix)
        _, accuracy = evaluate(model, state, test, test_ix)
        yield dict(dataset=args.dataset, split=args.split, method=method, seed=args.seed,
                   clients=len(parts), batch=args.batch, lr=args.lr, round=t,
                   access="push" if method == "gossip" else args.access,
                   threshold=args.threshold if method == "event" else None,
                   trained=len(active), senders=len(order),
                   data_fraction=float(sizes[order].sum() / sizes.sum()),
                   compute_slots=compute, idle_slots=idle, collision_slots=collisions,
                   communication_slots=slots, elapsed_slots=elapsed,
                   global_loss=loss, test_accuracy=accuracy)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=PROFILES, default="synthetic")
    parser.add_argument("--split", choices=["iid", "noniid"], default="iid")
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--clients", type=int, default=100)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--access", choices=["adaptive", "fixed"], default="adaptive")
    parser.add_argument("--threshold", type=float, default=0.01, help="Event L2 threshold")
    parser.add_argument("--methods", nargs="+", choices=(*METHODS, "all"), default=["ddfl"])
    parser.add_argument("--output", type=Path, default=Path("runs/results.csv"))
    args = parser.parse_args()
    if not 2 <= args.clients <= 100 or min(args.batch, args.rounds) < 1 or args.seed < 0:
        parser.error("Use 2 to 100 clients, positive batch and rounds, and a nonnegative seed")
    if not 0 < args.lr < math.inf or not 0 <= args.threshold < math.inf:
        parser.error("Use a positive learning rate and a nonnegative event threshold")

    torch.set_num_threads(1)
    sizes = PROFILES[args.dataset][0] * np.arange(args.clients) + 1
    data = load_data(args.dataset, args.root, args.download, int(sizes.sum()), args.seed)
    parts = partition(data[0][1].numpy(), sizes, args.split, np.random.default_rng(args.seed))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = None
        for method in METHODS if "all" in args.methods else dict.fromkeys(args.methods):
            for row in simulate(args, method, data, parts):
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=row.keys())
                    writer.writeheader()
                writer.writerow(row)
            print(f"{method:10s}  slots={row['elapsed_slots']:.2f}  "
                  f"loss={row['global_loss']:.5f}  accuracy={row['test_accuracy']:.2%}")


if __name__ == "__main__":
    main()
