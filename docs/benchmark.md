# A benchmark in three dimensions

This page explains stage D with pictures: how your network gets from a flat telescope into space, and how one finds out
how good it is. The tasks are in [tasks/stageD_nubench/](../tasks/stageD_nubench/README.md), the code is part of the
package `nutel.nubench`. All events come from the benchmark NuBench
([arXiv:2511.13111](https://arxiv.org/abs/2511.13111)), which [nubench.md](nubench.md) sums up in one page.

## A telescope in space

<p align="center"><img src="img/benchmark/two_events.gif" width="760" alt="Animation: two events in a telescope with 115 strings; the light appears module by module, then the telescopes turn; on the left a long track of light, on the right a ball of light"></p>

**From a slice to the whole.** The telescopes of stages A to C were flat, a slice of water. A real one fills a piece of
the sea: this one has 115 strings with 18 modules each, and it is one kilometer wide. It is called Flower L, because its
strings stand like the seeds of a sunflower. A picture is always flat, so you have to turn the telescope to see how the
neutrino flew.

**Two kinds of events.** A neutrino is invisible until it meets a nucleus of the water. Then it can become a **muon**,
which flies on, and its light makes a long **track**. In the other events the neutrino only knocks particles out of the
nucleus and flies away, invisible as before. The particles stop after a few meters, and their light spreads from there
like a ball: a **cascade**.

**One row per module.** A module can record hundreds of pulses in one event. Here they are added up: the time of the
first light, and all the charge. So an event is a list again, with x, y, z, time and charge in every row. The noise has
been removed already.

## The same network, one number more

<p align="center"><img src="img/benchmark/network_in_space.gif" width="760" alt="Animation: a slowly turning telescope with one event; while the network learns, its arrow turns to the true path of the neutrino, and the typical error falls"></p>

**What changes.** In stage B a pulse had four numbers, and the direction was a point on a circle: two numbers. In space a
pulse has five numbers, and the direction is an arrow with three: how far to x, to y, and up. This is all that changes.
The pulses look at each other as before, and the network learns from examples.

## More energy, more light

<p align="center"><img src="img/benchmark/more_energy.gif" width="760" alt="Animation: eight events with more and more energy; more and more modules have light, the arrow of the network comes closer to the true path, and a dot moves down a curve of the error against the energy"></p>

**The energy** of a neutrino is given in **GeV**. With 20 GeV typically four modules see light, and four points say little
about a direction. With 50 000 GeV it is 100 to 200 modules. There is a second reason: a muon does not fly exactly in the
direction of its neutrino. The angle between the two is typically 7° at 20 GeV, and far below 1° at 50 000 GeV. So nobody
can be perfect at small energies, however good the network is.

## The same test for everybody

<p align="center"><img src="img/benchmark/more_events.gif" width="760" alt="Animation: a target with one dot per neutrino, the middle is the right direction; the more events a network has learned from, the closer the dots lie to the middle; next to it the typical error against the number of events, with the results of four networks of the paper"></p>

**What a benchmark is good for.** Two groups can compare their networks only if both test them with the same events. A
**benchmark** gives everybody the same events to learn from, and the same test. Nobody may learn from the test events: a
network could learn them by heart, and the test would say nothing about new ones.

**More examples.** Every dot on the target is one neutrino, and the middle is the right direction. The network is always
the same, with 159 000 weights. Only the number of neutrinos that it has learned from grows, and the dots move toward the
middle. The dashed lines are the four networks of the paper. They have more weights, the best one 114 million.

## In the package

| function | what it does |
|---|---|
| `load("data/nubench_test.h5")` | reads events of the benchmark |
| `show_event(events, i, view=30)` | draws an event, seen from any side |
| `linefit(events)` | the simple method in space |
| `median_error(found, true)` | the typical error of many directions |
| `PAPER` | the errors of the four networks of the paper |
| `Transformer(dimensions=3)` | the network for a telescope in space (in `nutel.nets`) |
| `predict_direction(network, pulses)` | its directions, arrows of length 1 (in `nutel.nets`) |
| `pretrained("nubench")` | the ready network that has learned from a million events (in `nutel.nets`) |

[examples/make_nubench_data.py](../examples/make_nubench_data.py) fetches the data of the tasks, and
[examples/train_ready_networks.py](../examples/train_ready_networks.py) shows how the ready network was trained.
