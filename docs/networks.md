# How a network reads light

This page explains stage B with pictures: how a neural network finds the direction of a muon from the light in the
telescope. The tasks are in [tasks/stageB_networks/](../tasks/stageB_networks/README.md), the code is part of the
package `nutel.nets`. Every picture shows real events of the toy and the real numbers inside a trained network. What a
model, a loss and a training are is explained in [What is machine learning?](machine_learning.md)

## An event is a list of pulses

<p align="center"><img src="img/networks/event_is_a_list.gif" width="760" alt="Animation: a muon crosses the telescope, its light sweeps over the modules, and every pulse becomes a row of a table"></p>

**From the water to a table.** Neutrinos are invisible, but some of them make a **muon**, a fast particle that emits
**Cherenkov light** in water. The two blue lines are the front of this light, which moves along with the muon. **Optical
modules** are light sensors that hang on long **strings**; all of them together are a **neutrino telescope**. When a
module sees light, it records a **pulse**: its position (x and z), the time, and the **charge**, a number for the amount
of light. One muon with all its pulses is an **event**.

Not every pulse comes from the muon. Sea water glows a little by itself, so modules also record pulses at random times.
This is **noise**. The list does not say which pulses are noise.

What we want to know is the **direction** of the muon. The **angular error** is the angle between the true and the found
direction. "Typically 7° off" means: half of the events are better than 7°, half are worse. If you only guess, you are
typically 90° off.

## From a list to a direction

<p align="center"><img src="img/networks/network.gif" width="760" alt="Animation: pulses fly from the event into the network, each becomes a row of numbers, three rounds of attention follow, then an average and a direction"></p>

**The way through the network.** The network is a **transformer**, the same kind of network that reads and writes texts.
There the input is a list of words, here it is a list of pulses.

1. Every pulse becomes a **vector**: a row of 64 numbers that describes it.
2. Three times, the pulses look at each other, and every vector is updated with what its pulse has seen. This is called
   **attention**.
3. The average of all vectors describes the event, and two more layers turn it into a direction.

It does not matter in which order the pulses stand in the list. Inside the network there are 159 000 **weights**:
numbers that are random at first and get their values in the training.

## Attention

<p align="center"><img src="img/networks/attention.gif" width="760" alt="Animation: one pulse after another looks at all the others, thick lines show much attention, and the pulses that get much attention become bright; they lie along the track of the muon"></p>

**Who looks at whom.** Every pulse spreads its attention over all pulses: much for those that help it, little for the
others. A pulse that gets much attention from the others counts more, and the pictures draw it brighter. The bright
pulses lie along the track of the muon. Yellow is light of the muon, red is noise; the network does not know that.

## Training: learning from examples

<p align="center"><img src="img/networks/training.gif" width="760" alt="Animation: twelve events with the true track and the direction from the network; before the training the arrows are random, and with every epoch more of them lie along the tracks"></p>

**Twelve muons during the training.** The network gets muons whose direction we know, because we have simulated them. It
answers, and the **loss** measures how wrong the answers are. Then all weights move a small step, so that the loss
becomes smaller. One pass over all training events is an **epoch**.

The twelve muons in the picture are **test events**: the network has never seen them. Only such events show how good it
really is.

## What the network has learned

<p align="center"><img src="img/networks/noise_goes_dark.gif" width="760" alt="Animation: one event in the telescope, light of the muon yellow, noise red; while the network learns directions, the red pulses go dark and its arrow turns to the true track; two plots show the falling error and the falling attention on noise"></p>

**The noise goes dark.** Red is noise. We know that from the simulation, but the network does not: it only gets the list
of pulses, and it learns only directions. The brighter a pulse, the more the network looks at it. During the training
the red lights go out. The plots show the same for all test muons: less attention goes to noise, and the error falls.
Noise leads the network astray, so it learns to ignore it, and nobody has to tell it what noise is.

Dark does not mean noise, though. Many pulses of the muon are dark, too: the network does not need all of them.

<p align="center"><img src="img/networks/take_away.gif" width="760" alt="Animation: pulses are taken away from one event; without most of the darkest pulses the direction stays nearly right, without a third of the brightest ones it turns away from the track"></p>

**A test.** Take away nearly all of the darkest pulses, and the network still finds the direction. Take away a third of
the brightest ones, and it gets lost. So it really uses the pulses that it looks at.

## In the package

| function | what it does |
|---|---|
| `pulse_set(data)` | makes the lists of pulses ready for a network |
| `Transformer()` | a new network with random weights |
| `fit(network, pulses, epochs=5)` | trains the network |
| `predict_angle(network, pulses)` | finds the direction of every event [rad] |
| `pulse_attention(network, data, i)` | how much the network looks at every pulse of event `i`: 1 is an equal share for all |
| `pretrained("one-telescope")` | loads a ready network that has seen 100 000 muons |
| `median_error(angle, truth)` | the typical angular error [degrees] (in `nutel.toy`) |
| `show_event(data, i)` | draws an event (in `nutel.toy.water`) |

[examples/make_network_data.py](../examples/make_network_data.py) makes the data of the tasks, and
[examples/train_ready_networks.py](../examples/train_ready_networks.py) shows how the ready networks were trained.

## Read more

- A. Vaswani et al., "Attention Is All You Need", [arXiv:1706.03762](https://arxiv.org/abs/1706.03762) (2017): the paper
  that introduced the transformer.
- H. Bukhari et al., "IceCube - Neutrinos in Deep Ice: The Top 3 Solutions from the Public Kaggle Competition",
  [arXiv:2310.15674](https://arxiv.org/abs/2310.15674) (2023): a public competition to find directions in the telescope
  IceCube at the South Pole. All three winning solutions used transformers.
