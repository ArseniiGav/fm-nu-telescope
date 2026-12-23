# A benchmark in three dimensions

This page explains stage D with pictures: how your network gets from two dimensions to three, and how one finds out how
good it is. The tasks are in [tasks/stageD_nubench/](../tasks/stageD_nubench/README.md), the code is part of the
package `nutel.nubench`. All events come from the benchmark NuBench
([arXiv:2511.13111](https://arxiv.org/abs/2511.13111)), which [nubench.md](nubench.md) sums up in one page.

## A telescope in three dimensions

<p align="center"><img src="img/benchmark/two_events.gif" width="760" alt="Animation: two events in a telescope with 115 strings; the light appears module by module, then the telescopes turn; on the left a long track of light, on the right a ball of light"></p>

**From a slice to the whole.** The telescopes of stages A to C were flat, a slice of water. A real one fills a piece of
the sea: this one has 115 strings with 18 modules each, and it is one kilometer wide. It is called Flower L, because its
strings stand like the seeds of a sunflower. A picture is always flat, so you have to turn the telescope to see how the
neutrino flew.

**Two kinds of events.** A neutrino is invisible until it meets a nucleus of the water. Then it can become a **muon**,
which flies on, and its light makes a long **track**. In the other events the neutrino only knocks particles out of the
nucleus and flies away, invisible as before. The particles stop after a few meters, and their light spreads from there
like a ball: a **cascade**. The ball is not the same on all sides, though: most of the light flies forward. So a network
can find the direction of these events, too.

**One row per module.** A module can record dozens of pulses in one event. Here they are added up: the time of the
first light, and all the charge. So an event is a list again, with x, y, z, time and charge in every row. The noise has
been removed already.

## The same network, one number more

<p align="center"><img src="img/benchmark/network_in_space.gif" width="760" alt="Animation: a slowly turning telescope with one event; while the network learns, its arrow turns to the true path of the neutrino, and the typical error falls"></p>

**What changes.** In stage B a pulse had four numbers, and the direction was a point on a circle: two numbers. Now a
pulse has five numbers, and the direction is an arrow with three: how far to x, to y, and up. This is all that changes.
The pulses look at each other as before, and the network learns from examples.

## More energy, more light

<p align="center"><img src="img/benchmark/more_energy.gif" width="760" alt="Animation: eight events with more and more energy; more and more modules have light, the arrow of the network comes closer to the true path, and a dot moves down a curve of the error against the energy"></p>

**The energy** of a neutrino is given in **GeV**. With 20 GeV typically four modules see light, and four points say
little about a direction. With 50 000 GeV it is 100 to 200 modules. There is a second reason: a muon does not fly
exactly in the direction of its neutrino. The angle between the two is typically 6° at 20 GeV, and far below 1° at 50
000 GeV. So nobody can be perfect at small energies, however good the network is.

## The same test for everybody

<p align="center"><img src="img/benchmark/more_events.gif" width="760" alt="Animation: a target with one dot per neutrino, the middle is the right direction; the more events a network has learned from, the closer the dots lie to the middle; next to it the typical error against the number of events, with the results of four networks of the paper"></p>

**What a benchmark is good for.** Two groups can compare their networks only if both test them with the same events. A
**benchmark** gives everybody the same events to learn from, and the same test. Nobody may learn from the test events: a
network could learn them by heart, and the test would say nothing about new ones.

**More examples.** Every dot on the target is one neutrino above 1000 GeV that made a muon, and the middle is the right
direction. Dots on the edge are more than 30° off. The network is always the same, with 159 000 weights. Only the number
of neutrinos that it has learned from grows, and the dots move toward the middle. The dashed lines are the four networks
of the paper. They have more weights, the best one 114 million.

## One network for many telescopes

<p align="center"><img src="img/benchmark/five_telescopes.gif" width="760" alt="Animation: five telescopes side by side at the same scale, from three strings to 1211; in each of them the light of one event appears; Flower L has a frame, it is new for the network"></p>

**Five telescopes.** The telescopes of NuBench are inspired by real and planned ones: Triangle by P-ONE, Cluster by
Baikal-GVD, Flower L by KM3NeT, Hexagon by IceCube and Flower XL by TRIDENT. They have 3 to 1211 strings, about 50 to
125 m apart. But a muon flies through each of them in the same way, and its light moves through the water in the same
way, too.

<p align="center"><img src="img/benchmark/a_new_telescope.gif" width="760" alt="Animation: two networks look for directions in five telescopes, one target for each; the dots of the specialist lie near the middle only in its own telescope, those of the network with experience in all five"></p>

**A special network and a network with experience.** Both networks are equally large, and both have learned from a
million events. The first one has seen only Flower L. There it is typically 3° off, but in the other telescopes 12° to
70°. The second one has seen the four others, 250 000 events in each, and it is 3° to 8° off in them. In Flower L it is
only 3° off, too, although it has never seen an event there. The numbers and the dots are for neutrinos above 1000 GeV
that made a muon. The rings are at 15°, 30° and 45°, and dots on the edge are farther off.

**Why 70° in Flower XL?** It looks like Flower L, but it is four times as wide. Most of its modules stand at places that
the first network has never seen, and a network does not know what to do with numbers far from those of its examples.
Move every event to the middle of the telescope, and the same network is only 3° off there, too. In Triangle and Cluster
this does not help: there the network is really lost.

<p align="center"><img src="img/benchmark/own_events.gif" width="760" alt="Animation: two targets, one for a network that learns Flower L from scratch and one for a network with experience; with more and more own events the dots of both come closer to the middle; in the plot the error of the network with experience is always smaller"></p>

**Better at home, too.** Now both networks learn from the same events of Flower L. One starts from scratch, the other
one goes on from its experience. With 1000 own events the experience makes the error almost three times smaller, 3.4°
instead of 9.3°. The more own events there are, the smaller is the advantage. With a million it is 2.6° against 2.9°.
The neutrinos are of the same kind as before. The rings are at 10°, 20° and 30°, and dots on the edge are farther off.

**A few own events bring little.** The dotted line is the network with experience before it has seen any event of Flower
L. The first 10 000 events hardly change it, because it knows most of it already. With only 1000 events it needs a small
learning rate, otherwise it gets worse than before.

**Why not many special networks?** Each of them would only know the events of its own telescope. But the light of a muon
moves in the same way everywhere, so one network can learn from all events together. One that has learned in all five
telescopes is as good in Flower L as the special one, and it works in the four others, too. And a new telescope, which
has only few events of its own, does not have to start from zero. This is the idea of a **foundation model**: learn once
from many telescopes, then go on in each of them.

## In the package

| function | what it does |
|---|---|
| `load("data/nubench_test.h5")` | reads events of the benchmark |
| `show_event(events, i, view=30)` | draws an event, seen from any side |
| `linefit(events)` | the simple method in three dimensions |
| `median_error(found, true)` | the typical error of many directions |
| `PAPER` | the errors of the four networks of the paper |
| `Transformer(dimensions=3)` | the network for a telescope in three dimensions (in `nutel.nets`) |
| `predict_direction(network, pulses)` | its directions, arrows of length 1 (in `nutel.nets`) |
| `pretrained("nubench")` | a ready network that has learned from a million events in Flower L (in `nutel.nets`) |
| `pretrained("four-telescopes")` | the same from a million events in the four other telescopes (in `nutel.nets`) |
| `events.keep_modules(keep)` | the same events in a telescope with only some of the modules |
| `events.string` | the string on which every module hangs |

[examples/make_nubench_data.py](../examples/make_nubench_data.py) fetches the data of the tasks, and
[examples/train_ready_networks.py](../examples/train_ready_networks.py) shows how the ready networks were trained.
