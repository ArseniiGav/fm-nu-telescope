# Tasks: A benchmark in three dimensions

The telescopes of stages B and C were flat, and nobody else has worked with them. Now you take your network to a
telescope in three dimensions, with the events of a **benchmark**: the same data and the same test for everybody. How
good is your network, compared with those of researchers? And can one network work in telescopes that it has never seen?

<p align="center"><img src="../../docs/img/benchmark/more_events.gif" width="760" alt="Animation: a target with one dot per neutrino, the middle is the right direction; the more events a network has learned from, the closer the dots lie to the middle; next to it the typical error against the number of events, with the results of four networks of the paper">
<br><em>Every dot is one neutrino above 1000 GeV that made a muon, and the middle is the right direction. The network is
always the same, only the number of neutrinos that it has learned from grows. Dashed: the networks of the paper. Dots
on the edge are more than 30° off.</em></p>

- **Core tasks:** D1 to D4 (about 4 hours). **Bonus:** DB.
- **One week, one meeting.** For every section, be ready to explain its figure in your own words and to answer its
  "why" question (both are named under the section title).
- The question IDs (D1.1, D1.2, ...) are fixed: we go through the answers by ID together.
- **Levels**, as in stage B. *easy*: run a given cell, change a number, say what you see. *medium*: a few lines of your
  own code.
- **All the code of the core tasks is there**, in [notebooks/03_nubench.ipynb](../../notebooks/03_nubench.ipynb). Your
  part is to look and to explain.
- Background: [docs/benchmark.md](../../docs/benchmark.md) explains every step with an animation, and
  [docs/nubench.md](../../docs/nubench.md) sums up the benchmark in one page.
- **Where to run.** A laptop is enough, without a GPU. The training takes two to four minutes.

## Set-up and data

Update your clone and install again:

```bash
git switch main
git pull
source .venv/bin/activate
python -m pip install -e ".[analysis,dev]"
python examples/make_nubench_data.py
python -m jupyter lab notebooks/03_nubench.ipynb
```

On Windows the third line is `.venv\Scripts\activate`. The fifth line fetches 187 MB from the server of the benchmark,
once, and makes two small files:

| file | what | used in |
|---|---|---|
| `data/nubench_train.h5` | 25 000 neutrinos with known directions, to learn from | D2, D4 |
| `data/nubench_test.h5` | 25 000 other neutrinos, a part of the test of the benchmark | D1 to D4 |

In Jupyter, first save your own copy of the notebook (File > Save Notebook As, `my_nubench.ipynb`) and work there.

**What to hand in** is as in [stage B](../stageB_networks/README.md#set-up-and-data): your copy of the notebook, with your
answers below the questions.

## Words

The words of [stage B](../stageB_networks/README.md#words) and [stage C](../stageC_telescopes/README.md#words), and these:

| word | meaning |
|---|---|
| benchmark | the same data and the same test for everybody, so that results can be compared |
| NuBench | a benchmark for neutrino telescopes, made by researchers in 2025 |
| event with a muon (track) | the neutrino meets a nucleus of the water and makes a muon, which flies on and leaves a long track of light |
| event without a muon (cascade) | the neutrino leaves only a short shower of particles, and so a ball of light |
| energy | how much energy the neutrino had, in GeV. A proton at rest has about 1 GeV |
| direction in space | an arrow with three numbers: how far to x, to y, and up |
| special network | here: a network that has learned in one telescope only, like yours in D2 |
| network with experience | here: a network that has learned in other telescopes before |

---

## D1 Events in three dimensions (about 1 hour)

<p align="center"><img src="../../docs/img/benchmark/two_events.gif" width="760" alt="Animation: two events in a telescope with 115 strings; the light appears module by module, then the telescopes turn; on the left a long track of light, on the right a ball of light">
<br><em>Two neutrinos in the same telescope. With a muon there is a long track of light, without one only a
ball.</em></p>

**Goal:** see what a telescope records in three dimensions, and find the number that your network has to beat.

**Data:** the test events. They come from the telescope Flower L, and so do the training events.

**From the package:** `show_event`, `linefit`, `median_error`, all from `nutel.nubench`.

**At the meeting.** *Figure:* an event with a muon and one without (D1.2). *Why:* why is the direction so much harder to
find without a muon?

**D1.1** *(easy)* Choose three events with a muon and much light, and look at them from several sides. From where to
where did the neutrino fly? Guess before you look at the truth. How good were your guesses?

**D1.2** *(easy)* Compare events with a muon and events without. How do you tell them apart?

**D1.3** *(easy)* How far is the simple method typically off, with a muon and without?

**Deliverables:** your three events with your guesses (D1.1); a pair of events (D1.2); the two typical errors (D1.3).

**Hints**
- D1.1: from one side you see only two dimensions. Change the numbers in `views`.
- D1.1: yellow modules have seen light first, violet ones last.

## D2 One number more (about 1 hour)

<p align="center"><img src="../../docs/img/benchmark/network_in_space.gif" width="760" alt="Animation: a slowly turning telescope with one event; while the network learns, its arrow turns to the true path of the neutrino, and the typical error falls">
<br><em>The network of stage B in three dimensions. It gets one number more per pulse and gives one more. While it
learns, its arrow turns to the true path of the neutrino.</em></p>

**Goal:** your network of stage B learns directions in space, with hardly any change.

**Data:** 20 000 of the training events, and the test events.

**From the package:** `Transformer(dimensions=3)`, `fit`, `predict_direction`.

**At the meeting.** *Figure:* the error against the energy (D2.3). *Why:* why does a neutrino with much energy have a
better direction?

**D2.1** *(easy)* Compare the flat network with the one for three dimensions. Which numbers go in, and which come
out? Why is one angle not enough any more?

**D2.2** *(easy)* Guess first: can the network beat the simple method here, too? Then train it for five epochs. Was your
guess right?

**D2.3** *(easy)* How do the error and the light change with the energy of the neutrino?

**Deliverables:** the numbers in and out (D2.1); the typical errors of the network, with a muon and without (D2.2); the
error and the light against the energy (D2.3).

**Hints**
- D2.1: a pulse of stage B was a row with x, z, time and charge.
- D2.3: the axes are logarithmic. From one vertical line to the next, the energy grows by a factor of ten.

## D3 Your place in the benchmark (about 1 hour)

**Goal:** compare your network with the simple method, with a ready one, and with four networks of researchers.

**Data:** the test events above 1000 GeV, as in the table of the paper.

**From the package:** `pretrained("nubench")`, and `PAPER` with the results of the paper.

**At the meeting.** *Figure:* the places of all networks (D3.1). *Why:* why does everybody test with the same events, and
why must nobody learn from them?

**D3.1** *(easy)* Where does your network stand? And the ready one?

**D3.2** *(easy)* The ready network is exactly as large as yours, but it has learned from a million events. What did they
bring?

**D3.3** *(easy)* The best network of the paper has 114 million weights and has learned from many millions of events.
Yours has 159 000 weights. What would you try first to climb higher? Name two ideas.

**Deliverables:** the figure with all places (D3.1); the error of your network and of the ready one (D3.2); your ideas
(D3.3).

**Hints**
- D3.1: the axis is logarithmic. A step to the left can mean half the error.
- D3.2: not everything comes from the additional events, because the ready network has also learned for longer. With 20
  epochs instead of five, your network would be 5° off with a muon instead of 7°.
- D3.3: think of the data, of the network, and of the training.

## D4 One network for many telescopes (about 1 hour)

<p align="center"><img src="../../docs/img/benchmark/five_telescopes.gif" width="760" alt="Animation: five telescopes side by side at the same scale, from three strings to 1211; in each of them the light of one event appears; Flower L has a frame, it is new for the network">
<br><em>Five telescopes of NuBench at the same scale, each with the light of one event. The network with experience
has learned in four of them. Flower L is new for it.</em></p>

<p align="center"><img src="../../docs/img/benchmark/a_new_telescope.gif" width="760" alt="Animation: two networks look for directions in five telescopes, one target for each; the dots of the specialist lie near the middle only in its own telescope, those of the network with experience in all five">
<br><em>Every dot is one neutrino above 1000 GeV that made a muon, and the middle is the right direction. The first
network, the ready one of D3, has learned only in Flower L and gets lost elsewhere. The second one has learned in the
four others, and it also finds its way in Flower L. Dots on the edge are more than 45° off.</em></p>

**Goal:** a small **foundation model**. One network learns from many telescopes. When it and a special network then learn
from the same events of one telescope, it is the better one. It even finds its way in a telescope that it has never seen,
if this one is not too different from the others.

**Data:** 20 000 of the training events, and the test events.

**From the package:** `pretrained("four-telescopes")`, `fit`, `keep_modules`.

**At the meeting.** *Figure:* the errors of both networks against the number of strings (D4.4). *Why:* why does one
train one network for many telescopes, and not a special network for each of them?

**D4.1** *(easy)* Look at the five telescopes in the first picture of D4 on the sheet. What is different, and what is the
same everywhere? Which one is most like Flower L?

**D4.2** *(easy)* The network with experience has learned in the four other telescopes. It has never seen a neutrino in
Flower L. Guess first: is it better or worse there than your network, which has learned from 20 000 neutrinos in Flower
L? Then test it.

**D4.3** *(easy)* A fair contest at home: now the network with experience learns from the same 20 000 neutrinos of Flower
L as yours, also for five epochs. Which of the two is better, and why?

**D4.4** *(easy)* Build your own telescope: take strings away from Flower L. How good are both networks in it, and in
which telescope would you use a special network?

**Deliverables:** your comparison of the telescopes (D4.1); the errors in Flower L before and after the training (D4.2,
D4.3); the errors in your own telescopes (D4.4).

**Hints**
- D4.1: the table in [docs/nubench.md](../../docs/nubench.md#the-seven-data-sets) has the distances between the strings.
- D4.3: the call of `fit` is the same as in D2.2. Going on with the training of a ready network is the fine-tuning of
  stage C. This network knows most of it already, so its own events bring only a little. If you give it only
  1000 of them, take a smaller learning rate, for example `lr=1e-4`. Otherwise it gets worse than before.
- D4.4: every module records its light on its own. So a telescope with fewer strings sees the same light in the strings
  that it has.
- D4.4: try very few strings, too, for example `steps = (1, 2, 4, 8, 12)`. No telescope that the network with experience
  knows looks like that. Does its experience still help there?

## DB Bonus

**DB1** *(easy)* How much do more events help? Train with 1000, 3000, 10 000 and 20 000 events, and draw the typical error
against the number of events, with two logarithmic axes. What do you expect for a million events? Compare with the ready
network.

**DB2** *(medium)* What does the network look at in three dimensions? Draw an event with `brightness`, and turn it.

**Hints**
- DB1: small sets need more epochs, for example 100, 40, 20 and 20. This takes about half an hour. The axes:
  `ax.set(xscale="log", yscale="log")`.
- DB2: `pulse_attention(ready, test, i)` works as in stage B.
