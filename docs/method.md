# Reconstructing DDFL

This is an independent, single-process implementation of Algorithm 1 in
[Decentralized Federated Learning Over Random Access Channel](https://doi.org/10.1109/LWC.2024.3458920).
Its goal is to make the selection rule, contention process and learning
trajectory inspectable. Results depend on the modeling choices below.
Only synthetic runs are used for the offline checks.

## Round mechanics

1. All devices start with identical weights. In round zero every device
   broadcasts its update and a class-count vector. The simulator holds a
   single copy of this table. Every peer can derive the same averages and
   contender count from it. Label counts may reveal information about a
   device. No formal privacy guarantee is assumed.
2. At round $t>0$ a device trains and contends if any of its class counts
   exceeds that class's network mean divided by $c_1 t+c_2$ (Eq. 20).
   Equality does not qualify. A round without candidates leaves the model
   and slot count unchanged and advances the round index.
3. Each active device shuffles its own training examples and performs
   one local epoch of plain SGD on cross-entropy, including a short final
   minibatch. Each delta is measured from the same starting weights.
   Inactive devices receive the new state without contributing a delta.
4. With $m$ pending senders, each attempts independently with probability
   $1/m$. Zero attempts consume an idle slot. Multiple attempts consume a
   collision slot. A single attempt delivers one update to all peers and
   removes its sender. A shared success signal and a synchronized clock
   are assumed. The fixed variant holds the probability at the reciprocal
   of the initial candidate count for that round.
5. Eq. (5) adds each received delta times the sender's sample count divided
   by the total sample count **across all devices**. All peers receive the
   same packets, including their own contributions. The code computes one
   common result to avoid storing identical replicas. There is no server
   decision or aggregation traffic.

A slot represents one complete update. No packet fragmentation, header,
control, or reception cost is added. Computation and communication are
sequential. Simulated parallel training costs the maximum local step count
times the configured batch size divided by throughput, including padding
for timing only (Eq. 8). Communication slots are sampled. For fixed $p$
the expected wait with $m$ remaining is $1/[mp(1-p)^{m-1}]$ (Eq. 9).
The test suite checks this for two contenders.

## Data and defaults

The following values follow Section IV. Device indices $k$ start at one.
The default uses 100 devices, batch size 64 and learning rate 0.001.
The round count is explicit and starts at round zero.

| Dataset | Samples on device k | Samples per slot | IID (c1, c2) | Non-IID (c1, c2) |
|---|---|---:|---|---|
| MNIST | 10(k−1)+1 | 250 | 0.0015, 0.45 | 0.0006, 0.12 |
| CIFAR-10 | 9(k−1)+1 | 100 | 0.001, 0.45 | 0.005, 0.3 |

These sizes allocate 49,600 MNIST or 44,650 CIFAR-10 training examples
at 100 devices. Unassigned examples are excluded. IID uses a random
permutation without replacement. Non-IID assigns clients from largest to
smallest, drawing two distinct classes weighted by remaining capacity
and splitting the count as evenly as possible. A one-example device can
hold only one class. Examples are never duplicated. The paper leaves the
precise allocation procedure open.

The paper does not specify a network architecture. Here MNIST uses a
linear classifier and CIFAR-10 uses two convolution and pooling blocks
followed by a linear head. Pixels are divided by 255. There is no
augmentation. Synthetic runs use ten noisy 8×8 Gaussian prototypes, a
linear head, and the MNIST size and timing profile. Synthetic data serve
only to exercise the implementation. Seeds control partitions, initial
weights, local shuffles and channel draws. Different methods reuse the
same data and per-client shuffles for matching rounds.

## Comparisons

| CLI method | Decision |
|---|---|
| ddfl | Class-count eligibility and adaptive broadcast by default |
| fedavg | Full participation over the same channel |
| ds50, ds25 | Largest half or quarter by training-set size |
| rs50, rs25 | Fresh uniform subset of half or one quarter without replacement |
| event | All train. Send initially and whenever local weights move farther than the L2 threshold from the last transmitted local weights |
| committee | All train. A random tenth forms a reference mean delta. The closest half by Euclidean distance transmit |
| gossip | DDFL selection with serial random push in place of broadcast |

Fractional group sizes are rounded down, with at least one device.
The event, committee and gossip rows are **proxies**. The paper leaves
their full settings unspecified. The event threshold defaults to 0.01.
The committee approximation omits selection and validation traffic and
does not implement the complete CMFL protocol. For the gossip comparison,
each update propagates separately. A holder contacts a random different
peer each slot. With $r$ holders the probability of informing a new peer
is $(K-r)/(K-1)$. The simulator samples geometric waiting times until
everyone has each update. This assumes perfect links and no parallelism.
Gossip changes dissemination cost and retains the DDFL update rule.

## Running experiments

Install the pinned dependencies with Python 3.11. Run from the project root.

~~~sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python ddfl.py --dataset synthetic --clients 12 --rounds 3 --methods all --output runs/smoke.csv
python ddfl.py --dataset mnist --split iid --rounds 100 --methods all --download --output runs/mnist.csv
python ddfl.py --dataset cifar10 --split noniid --rounds 100 --methods ddfl fedavg --download --output runs/cifar.csv
~~~

Remove the download flag for existing torchvision data and pass
`--root` to point at the dataset directory. Choose a distinct output
filename per run. Reusing a filename replaces the CSV. The seed defaults
to zero. For a probability ablation, repeat a run with `--access fixed`.

The CSV contains one row per completed round. Global loss measures mean
cross-entropy on the assigned training union. Test accuracy is a fraction
on the untouched test split. The simulator reads these metrics after the
update for reporting only. The horizontal coordinate for comparing
methods is elapsed simulated slots. It excludes evaluation and is
independent of CPU wall time. Gossip leaves idle and collision counts
empty because those events are specific to shared broadcast.
