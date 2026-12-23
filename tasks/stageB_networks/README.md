# Tasks: A network learns to read light

A muon flies through the telescope, and its light makes a list of pulses. In which direction did it fly? In stage A a
simple formula answered. Now a neural network learns to answer, from examples. The first section shows what that means:
what machine learning is, what happens in a training, and which numbers you choose yourself.

<p align="center"><img src="../../docs/img/networks/noise_goes_dark.gif" width="760" alt="Animation: one event in the telescope, light of the muon yellow, noise red; while the network learns directions, the red pulses go dark and its arrow turns to the true track; two plots show the falling error and the falling attention on noise">
<br><em>A network learns the directions of muons. Red is noise, and the brighter a pulse, the more the network looks at
it. Nobody tells it what noise is: the red lights go out by themselves.</em></p>

- **Core tasks:** B0 to B3 (about 4 hours). **Bonus:** BB.
- **One week, one meeting.** For every section, be ready to explain its figure in your own words and to answer its
  "why" question (both are named under the section title).
- The question IDs (B1.1, B1.2, ...) are fixed: we go through the answers by ID together.
- **Levels.** *easy*: run a given cell, change a number, say what you see. *medium*: a few lines of your own code.
- **All the code of the core tasks is there**, in [notebooks/01_networks.ipynb](../../notebooks/01_networks.ipynb). Your
  part is to look and to explain.
- Background, with an animation for every step: [docs/machine_learning.md](../../docs/machine_learning.md) for B0,
  [docs/networks.md](../../docs/networks.md) for B1 to B3.
- **Where to run.** A laptop is enough, without a GPU. The longest training takes about two minutes.

## Set-up and data

Update your clone and install again:

```bash
git switch main
git pull
source .venv/bin/activate
python -m pip install -e ".[analysis,dev]"
python examples/make_network_data.py
python -m jupyter lab notebooks/01_networks.ipynb
```

On Windows the third line is `.venv\Scripts\activate`. The fifth line simulates the muons, once, in a few minutes:

| file | what | used in |
|---|---|---|
| `data/tracks_train.h5` | 20 000 muons with known directions, to learn from | B2 |
| `data/tracks_test.h5` | 5000 other muons, to see how good an answer is | B1 to B3 |

Section B0 needs no file, its muons are simulated in the notebook.

In Jupyter, first save your own copy of the notebook (File > Save Notebook As, `my_networks.ipynb`) and work there.

**What to hand in:** your copy of the notebook, with your answers below the questions. Two or three sentences per question
are enough.

## Words

Machine learning:

| word | meaning |
|---|---|
| machine learning | the computer finds a rule from examples. Nobody writes the rule down |
| example | a question with its right answer. The question is the input, the right answer is the label |
| model | a function with knobs. It turns an input into an answer |
| parameters (weights) | the knobs of a model. The training finds their values |
| neural network | a model that adds up many small parts, the neurons. Every neuron makes a line with a bend |
| loss | how wrong the answers are. The training makes it smaller |
| training | turning all knobs a little so that the loss falls, again and again (gradient descent) |
| learning rate | how large the steps of the training are |
| batch, epoch | a small group of examples, used for one step; one pass over all training examples |
| hyperparameters | the numbers that you choose before the training, like the learning rate or the number of neurons |
| training, validation, test | examples to learn from; others to choose the hyperparameters; others for the final result |
| overfitting | the network learns its examples by heart, even their noise, and gets worse on others |
| transformer | a network in which the elements of a list look at each other |
| attention | how much one pulse looks at another one |
| ready network (pretrained) | a network that somebody has trained already |

The telescope:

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

---

## B0 What is machine learning? (about 1 hour)

<p align="center"><img src="../../docs/img/machine_learning/learning_from_examples.gif" width="760" alt="Animation: a muon crosses the telescope, and every module of one string adds a point to a plot, its height and the time of its first light; then the curve of a network moves into the points and answers for a module that is broken">
<br><em>Every module that sees the light gives one example: its height and the time. The network learns from eleven
modules. Then it answers for the broken one.</em></p>

<p align="center"><img src="../../docs/img/machine_learning/downhill.gif" width="760" alt="Animation: on the left a straight line turns until it lies on the points, on the right a glowing dot walks step by step to the deepest place of a sea floor, the map of the loss">
<br><em>Every place on the map is one line, and the deeper the water, the smaller its loss. The training walks downhill,
step by step.</em></p>

**Goal:** see how a machine learns, on a piece of the telescope that is small enough to see everything: one string.

**Data:** two muons, simulated in the notebook, and the first light of the twelve modules of one string.

**From the package:** `simulate`, `image`. The training itself is a few lines of PyTorch, and they are in the notebook.

**At the meeting.** *Figure:* the curve of the network and its two losses (B0.5). *Why:* why does the network learn even
the noise, if you let it?

**B0.1** *(easy)* A muon flies straight up, and the modules of one string see its light one after the other. One module
is broken. When would it have seen the light? How did you find your answer?

**B0.2** *(easy)* Now with a model: a straight line with two knobs, slope and offset. Turn them until the loss is as
small as you can get it. How did you know which way to turn?

**B0.3** *(easy)* Let the computer turn the knobs. The map shows its way for four learning rates. Which one is too
small, which one is too large, and how do you see it?

**B0.4** *(easy)* Another muon crosses the string, and its light makes a V. A straight line cannot follow it, but a
network can. How many neurons does it need at least? What does every neuron add to the curve?

**B0.5** *(easy)* A noisy night. The network sees eight modules, and four are hidden from it. What happens to the curve
and to the two losses when the training goes on for too long? When would you stop?

**B0.6** *(easy)* The number of neurons, the learning rate and the number of steps are hyperparameters: you choose them,
not the training. Find a choice with a smaller validation loss than ours. Who finds the best one?

**Deliverables:** your answer for the broken module (B0.1); your best line and its loss (B0.2); the ways on the map
(B0.3); the smallest network that follows the V (B0.4); the curve and the two losses (B0.5); your best hyperparameters
(B0.6).

**Hints**
- B0.2: change one knob a little. Did the loss fall? Then go on.
- B0.4: a small network often gets stuck, with two neurons in about four of five starts. One start that works shows that two
  can do it. For another start change the number in `new_network(neurons, seed=60)`.
- B0.5: which two of the examples are noise? Look at them in all three pictures.
- B0.6: change one number at a time.

## B1 An event is a list of pulses (about 1 hour)

<p align="center"><img src="../../docs/img/networks/event_is_a_list.gif" width="760" alt="Animation: a muon crosses the telescope, its light sweeps over the modules, and every pulse becomes a row of a table">
<br><em>A muon crosses the telescope, and every pulse becomes a row of a list: where, when, how much light. This list is
all that a network gets.</em></p>

**Goal:** see what the network gets, and find the number that it has to beat.

**Data:** the test events.

**From the package:** `show_event`, `causal_cleaning`, `linefit_events`, `median_error`.

**At the meeting.** *Figure:* one event with all pulses and after the cleaning, with the arrows of the simple method
(B1.3). *Why:* why does noise disturb the simple method so much?

**B1.1** *(easy)* Choose three events. For each, guess before you look at the truth: from where to where did the muon
fly? How do you see it?

**B1.2** *(easy)* Which pulses did you take for noise, and why? How good was your guess?

**B1.3** *(easy)* How far is the simple method typically off with all pulses, and how far after the cleaning? Look at your
three events, too.

**Deliverables:** your three events with your guesses (B1.1, B1.2); the two typical errors and the two pictures of one
event (B1.3).

**Hints**
- B1.1: the color of a pulse is its time. Yellow pulses come first, violet ones last.
- B1.3: an arrow shows only a direction, not where the muon flew.

## B2 Train a network (about 1 hour)

<p align="center"><img src="../../docs/img/networks/network.gif" width="760" alt="Animation: pulses fly from the event into the network, each becomes a row of numbers, three rounds of attention follow, then an average and a direction">
<br><em>The way through the network. Every pulse becomes a row of numbers, the pulses look at each other three times,
and their average gives the direction.</em></p>

<p align="center"><img src="../../docs/img/networks/training.gif" width="760" alt="Animation: twelve events with the true track and the direction from the network; before the training the arrows are random, and with every epoch more of them lie along the tracks">
<br><em>Twelve muons that the network has never seen. At first its arrows point anywhere. With every epoch more of them
follow the dashed tracks.</em></p>

**Goal:** a network learns to find the direction from examples, without any rule made by hand. The recipe is the one of
B0. Only the examples and the network are larger: the input is a whole list of pulses, the answer is a direction.

**Data:** 10 000 of the training events, and the test events.

**From the package:** `Transformer`, `fit`, `predict_angle`, `pretrained`.

**At the meeting.** *Figure:* the error against the number of epochs (B2.3). *Why:* why do we test the network with
muons that it has never seen?

**B2.1** *(easy)* Guess first: can a network that has seen 10 000 muons beat the simple method? Then train it for five
epochs. Was your guess right?

**B2.2** *(easy)* Look at the four worst answers. What do these events have in common?

**B2.3** *(easy)* Train longer. How does the error change with the number of epochs? When does the network beat the
simple method?

**B2.4** *(easy)* The ready network has seen ten times more muons. How much better is it?

**B2.5** *(easy)* The words of B0 for this network: how many parameters does it have, and which hyperparameters did we
choose? Change one of them and train for five epochs again. Is your choice better than ours?

**Deliverables:** the typical error after five epochs (B2.1); the four worst events (B2.2); the error against the number
of epochs, with the simple method and the ready network (B2.3, B2.4); your hyperparameters and their error (B2.5).

**Hints**
- B2.2: where does the muon pass, and how many of the pulses are its light? Is the line wrong, or only the arrowhead?
- B2.3: an epoch takes about ten seconds. Add more numbers to `all_epochs` to see where the network overtakes.
- B2.5: change one number at a time. To choose, we compare on validation events. In B2.3 we only watched the training on the
  test events and chose nothing.

## B3 What does the network look at? (about 1 hour)

<p align="center"><img src="../../docs/img/networks/attention.gif" width="760" alt="Animation: one pulse after another looks at all the others, thick lines show much attention, and the pulses that get much attention become bright; they lie along the track of the muon">
<br><em>Every pulse looks at all the others, and a thick line means much attention. Pulses that get much attention
become bright. They lie along the track of the muon.</em></p>

**Goal:** look into the network, and find out which pulses it uses.

**Data:** your networks of B2.3 and the test events.

**From the package:** `pulse_attention`, `keep_pulses`, and `show_event` with the option `brightness`.

**At the meeting.** *Figure:* one event in all your networks (B3.1). *Why:* the network has learned only directions, and
nobody has told it what noise is. Why does it ignore the noise?

**B3.1** *(easy)* The noise goes dark. Look at the same event in all your networks: a pulse is bright when it gets much
attention. After how many epochs does the noise go dark? Is it the same for your three events?

**B3.2** *(easy)* Is every dark pulse noise? Is every bright pulse light of the muon?

**B3.3** *(easy)* Take something away. Guess first: 80 % of the pulses are taken away, the darkest ones, random ones, or
the brightest ones. When does the network get lost? Then look.

**B3.4** *(easy)* How many of the darkest pulses can you take away before the network notices?

**Deliverables:** one event in all your networks (B3.1, B3.2); the errors without the darkest, random and brightest
pulses (B3.3); the error for several shares of the darkest pulses (B3.4).

**Hints**
- B3.1: red is noise. The network does not know that, only the simulation does. A single event can get a little worse
  while most of them get better.
- B3.4: change `share`, for example 0.5, 0.8, 0.9 and 0.95.

## BB Bonus

**BB1** *(easy)* Train with 1000 muons instead of 10 000. How good does the network get, and how many epochs does it
need? Does the noise go dark now?

**BB2** *(medium)* Make your own animation: the same event while the network learns.

**Hints**
- BB1: `pulse_set(training)[:1000]`.
- BB2: `history = fit(..., every=20)` keeps the network on its way. `history.snapshots` is a list of pairs, the number of
  steps and the weights, and `network.load_state_dict(weights)` brings one back. Draw the event for every snapshot, save
  the pictures and join them with Pillow (`images[0].save("b.gif", save_all=True, append_images=images[1:])`).
