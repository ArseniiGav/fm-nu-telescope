# One network for many telescopes

This page explains stage C with pictures: what happens when a network moves from one telescope to another. The tasks are
in [tasks/stageC_telescopes/](../tasks/stageC_telescopes/README.md). The network itself is that of [networks.md](networks.md).

## The same muon, different lists

<p align="center"><img src="img/many_telescopes/one_muon_six_telescopes.gif" width="760" alt="Animation: one muon and its light cross six telescopes with different strings at the same time; every telescope records other pulses"></p>

**One muon, six telescopes.** Neutrino telescopes are built in the sea, in lakes and in the ice, and no two are alike:
they differ in the number of strings, the distances, the water and the noise. The same muon leaves a different list of
pulses in each of them. One thing is the same everywhere: the muon flies straight, and its light moves along with it.

## A network knows its own telescope best

<p align="center"><img src="img/many_telescopes/wall_of_telescopes.gif" width="760" alt="Animation: 32 small pictures of telescopes with the typical error of a network in each; the network trained on one telescope is typically 6 degrees off, the one trained on 64 telescopes 3 degrees"></p>

**32 telescopes that no network has seen.** The first network has learned from 100 000 muons in one telescope. There it
is typically 3° off. In 32 other telescopes it is typically 6° off, and in some of them much more. The second network has
seen the same number of muons, but spread over 64 telescopes. In the 32 new ones it is typically 3° off.

A network learns what its examples have in common. If all examples come from one telescope, it also learns what is special
about this telescope. If they come from many, it has to learn what is true in all of them.

## What need not be learned twice

<p align="center"><img src="img/many_telescopes/experience.gif" width="760" alt="Animation: the same event of a new telescope in two networks that learn from the same 1000 muons; in the network from scratch all pulses stay equally dim, in the one with experience the light of the muon glows and the noise goes dark; two plots compare their errors and their attention on noise"></p>

**A new telescope.** It is almost five times as long as the one of stage B, its modules are far apart, and three of four
pulses are noise. Used **zero-shot**, without a single new example, even the network with experience is typically 39° off.
Then two networks learn from the same 1000 muons. The new one starts **from scratch**, with random weights, and still looks
at everything alike: 76 % of its attention goes to noise. The other one goes on from what it has learned in 64 telescopes.
This is called **fine-tuning**. It knows already what the light of a muon looks like among the noise, and that need not
be learned twice.

A network that has been trained once on many different examples, and is then fine-tuned for new tasks with a few examples,
is called a **foundation model**. The large language models work in this way.

## Forgetting

<p align="center"><img src="img/many_telescopes/forgetting.gif" width="760" alt="Animation: two dials with one needle per muon; while the network learns the new telescope, its needles gather around the true direction, and those of the telescope of stage B spread"></p>

**Learning has a price.** Every needle is one muon, and straight up means that its direction is right. While the network
learns the new telescope, nobody shows it the others any more. Its weights move, and what was right for the other
telescopes gets lost: the network **forgets**.

## In the package

| function | what it does |
|---|---|
| `pretrained("one-telescope")` | the ready network that has seen 100 000 muons in one telescope |
| `pretrained("64-telescopes")` | the ready network that has seen 100 000 muons in 64 telescopes |
| `fit(network, pulses, epochs=5)` | trains a new network, or goes on with one that knows something already |
| `sample_detectors(8, "default", seed=1)` | makes telescopes at random (in `nutel.toy`) |
| `simulate(muons, detectors=telescopes, seed=1)` | simulates muons that you choose, in any telescopes (in `nutel.toy`) |

[examples/make_telescope_data.py](../examples/make_telescope_data.py) makes the data of the tasks, and
[examples/train_ready_networks.py](../examples/train_ready_networks.py) shows how the two networks were trained.
