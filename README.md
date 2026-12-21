<div align="center">

# Decentralized Federated Learning Over Random Access Channel

**Yunseok Kang** · Jaeyoung Song<br>
Pusan National University

[![Paper](https://img.shields.io/badge/IEEE_Wireless_Communications_Letters-2024-00629B?style=flat-square)](https://doi.org/10.1109/LWC.2024.3458920)
[![Python](https://img.shields.io/badge/Python-3.11-3874A4?style=flat-square)](#quick-start)
[![PyTorch](https://img.shields.io/badge/PyTorch-CPU-DF5739?style=flat-square)](ddfl.py)

**JCR Q1 · Top 21.85%** in Telecommunications · [2023 JIF rank 26/119](https://www.cnb.uran.ru/dir_images/userfiles/files/IF_JCR%2723.pdf#page=50)

[Paper](https://doi.org/10.1109/LWC.2024.3458920) · [Quick start](#quick-start) · [Method and assumptions](docs/method.md) · [Citation](#citation)

</div>

## Which devices should compete for the channel?

When two devices broadcast at the same time, both updates are lost and the devices must try again. In decentralized federated learning, these collisions can make a training round expensive even if local computation is fast.

**Data-Driven Federated Learning (DDFL)** lets each device decide whether to contend using its class counts. As updates arrive, the remaining devices increase their transmission probability. All peers can carry out the same calculation without a central scheduler.

[![Four clients in a DDFL round. Clients 1 and 3 collide, then clients 1, 4 and 3 broadcast successfully. Each peer applies the same weighted updates.](assets/framework.png)](assets/framework.svg)

*An illustrative round after initialization.* Client 2 listens throughout. The collision leaves three contenders. After the first success, two devices remain and each attempts with probability 1/2. The final sender transmits with probability 1.

| Step | Local rule |
|---|---|
| Decide | Everyone participates in round zero and shares per-class counts. Later, a device participates if at least one count exceeds its class threshold. The threshold falls as training proceeds. |
| Broadcast | With *m* pending senders, each attempts with probability *1/m*. A sole sender succeeds and leaves contention. Idle slots and collisions consume time. |
| Update | Each peer adds the received model deltas weighted by the sender's share of **all** training examples, including the examples held by silent devices in the denominator. |

## Quick start

Use Python 3.11 in a fresh environment. The following run uses synthetic data on CPU.

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python ddfl.py --dataset synthetic --clients 12 --rounds 3 --methods ddfl fedavg --output runs/smoke.csv
```

To compare DDFL and full participation on MNIST with the same seed and partition, run

```sh
python ddfl.py --dataset mnist --split iid --download --clients 100 --rounds 10 --methods ddfl fedavg --seed 0 --output runs/mnist.csv
```

Use `--root` for a local torchvision data directory and omit `--download` for cached data. CIFAR-10 and two-label partitions are supported through `--dataset cifar10` and `--split noniid`.

Read `elapsed_slots` alongside `global_loss` and `test_accuracy`. Two methods can complete the same number of rounds with very different communication costs. The CSV also separates idle, collision and successful transmission slots. Each run replaces its output file.

## Scope

This is a **research reimplementation** of Algorithm 1 in a single-process simulator. The original experiment scripts and checkpoints are not included. The simulator models contention and local training. Comparisons with event triggering, committee selection and gossip use documented approximations. See the [model choices, baselines and timing conventions](docs/method.md) before comparing results with the paper.

<sub>Diagram drawn for this repository. The client-by-stage layout follows [Fig. 2 of Decentralized Dynamic Cooperation of Personalized Models for Federated Continual Learning, NeurIPS 2025](https://papers.nips.cc/paper_files/paper/2025/hash/a2582a9f63edd4dd9489bd59ed0b6fce-Abstract-Conference.html). The slot sequence illustrates DDFL.</sub>

## Citation

```bibtex
@article{kang2024decentralized,
  author  = {Kang, Yunseok and Song, Jaeyoung},
  title   = {Decentralized Federated Learning Over Random Access Channel},
  journal = {IEEE Wireless Communications Letters},
  year    = {2024},
  volume  = {13},
  number  = {11},
  pages   = {3207--3211},
  doi     = {10.1109/LWC.2024.3458920}
}
```
