# Tasks: a network learns to read light

A muon flies through the telescope, and its light makes a list of pulses. In which direction did it fly? In stage A a
simple formula answered. Now a neural network learns to answer, from examples.

<p align="center"><img src="../../docs/img/networks/noise_goes_dark.gif" width="760" alt="Animation: one event in the telescope, light of the muon yellow, noise red; while the network learns directions, the red pulses go dark and its arrow turns to the true track"></p>

- **One week, one meeting, about three hours.** You need no GPU and no physics beyond this page.
- **All the code is there**, in [notebooks/01_networks.ipynb](../../notebooks/01_networks.ipynb). Run a cell, look at the
  picture, change the number marked with "change me", run it again.
- **Your part is to look and to explain.** Answer in your own words, in the notebook, right below the questions. Two or
  three sentences are enough.
- [docs/networks.md](../../docs/networks.md) explains every step with a picture.

## Set-up (10 minutes)

In the folder of the repository:

```bash
git switch main
git pull
source .venv/bin/activate
python -m pip install -e ".[analysis,dev]"
python examples/make_network_data.py
python -m jupyter lab notebooks/01_networks.ipynb
```

On Windows the third line is `.venv\Scripts\activate`. The fifth line simulates the muons, once, in a few minutes. In
Jupyter, first save your own copy (File > Save Notebook As, `my_networks.ipynb`) and work there.

## Words

| word | meaning |
|---|---|
| neutrino telescope | light sensors in deep water or ice. Neutrinos are invisible, but some of them make a muon |
| muon | a fast particle that emits light in water (Cherenkov light) |
| optical module | one of the light sensors; many of them hang on a string |
| pulse | one signal of a module: where, when, how much light (charge) |
| event | one muon with all its pulses |
| noise | pulses that do not come from the muon |
| angular error | the angle between the true and the found direction |
| typically 7° off | half of the events are better than 7°, half are worse (the median) |
| LineFit | the simple method: the straight line that passes all pulses best, in space and time |
| causal cleaning | a rule made by hand: keep the pulses that fit together in space and time |
| training events, test events | events to learn from; other events, to see how good the network is |
| epoch | one pass over all training events |
| loss | how wrong the network is on the training events; the training makes it smaller |
| transformer | a network in which the elements of a list look at each other |
| attention | how much one pulse looks at another one |
| ready network (pretrained) | a network that somebody has trained already |

## B1 An event is a list of pulses

<p align="center"><img src="../../docs/img/networks/event_is_a_list.gif" width="760" alt="Animation: a muon crosses the telescope, its light sweeps over the modules, and every pulse becomes a row of a table"></p>

Choose three events. For each, guess before you look at the truth.

- **(a)** From where to where did the muon fly? How do you see it?
- **(b)** Which pulses did you take for noise, and why? How good was your guess?

## B2 The number to beat

- **(a)** How far is the simple method typically off with all pulses, and how far after the cleaning?
- **(b)** Look at your three events again. What does the noise do to the simple method?

## B3 Train a network

<p align="center"><img src="../../docs/img/networks/network.gif" width="760" alt="Animation: pulses fly from the event into the network, each becomes a row of numbers, three rounds of attention follow, then an average and a direction"></p>

- **(a)** Guess first: can a network that has seen 10 000 muons beat the simple method? Then train it. Was your guess
  right?
- **(b)** Look at the four worst answers. What do these events have in common?

## B4 Train longer

<p align="center"><img src="../../docs/img/networks/training.gif" width="760" alt="Animation: twelve events with the true track and the direction from the network; before the training the arrows are random, and with every epoch more of them lie along the tracks"></p>

- **(a)** How does the error change with the number of epochs? When does the network beat the simple method?
- **(b)** The ready network has seen ten times more muons. How much better is it?

## B5 The noise goes dark

<p align="center"><img src="../../docs/img/networks/attention.gif" width="760" alt="Animation: one pulse after another looks at all the others, thick lines show much attention, and the pulses that get much attention become bright; they lie along the track of the muon"></p>

The same event, seen by your networks of B4. A pulse is bright when it gets much attention.

- **(a)** After how many epochs does the noise go dark? Is it the same for your three events?
- **(b)** Is every dark pulse noise? Is every bright pulse light of the muon?

## B6 Take something away

- **(a)** Guess first: 80 % of the pulses are taken away, the darkest ones, random ones, or the brightest ones. When does
  the network get lost? Then look.
- **(b)** How many of the darkest pulses can you take away before the network notices?

## At the meeting

Bring your notebook and one picture of B5. Explain the picture in your own words, as if to a friend who has never heard
of neural networks. Then we discuss together: the network was trained only with directions. Nobody has told it what noise
is. Why does it ignore the noise?

## Bonus

- **BB1** Train with 1000 muons instead of 10 000. How good does the network get, and how many epochs does it need? Does
  the noise go dark now?
- **BB2** Make your own animation. `history = fit(..., every=20)` keeps the network on its way: `history.snapshots` is a
  list of pairs, the number of steps and the weights. `network.load_state_dict(weights)` brings one back. Draw the same
  event for every snapshot and save the pictures.
