# Tasks: One network for many telescopes

In stage B a network learned to read the light of one telescope. But there are many telescopes in the world, and no two
are alike. Must a network start from zero every time? In this stage you find out what it can take along.

<p align="center"><img src="../../docs/img/many_telescopes/experience.gif" width="760" alt="Animation: the same event of a new telescope in two networks that learn from the same 1000 muons; in the network from scratch all pulses stay equally dim, in the one with experience the light of the muon glows and the noise goes dark; two plots compare their errors and their attention on noise">
<br><em>Two networks learn from the same 1000 muons of a new telescope. The one with experience from other telescopes
finds the light of the muon among the noise. The new one still looks at everything alike.</em></p>

- **Core tasks:** C1 to C3 (about 3 hours). **Bonus:** CB.
- **One week, one meeting.** For every section, be ready to explain its figure in your own words and to answer its
  "why" question (both are named under the section title).
- The question IDs (C1.1, C1.2, ...) are fixed: we go through the answers by ID together.
- **Levels**, as in stage B. *easy*: run a given cell, change a number, say what you see. *medium*: a few lines of your
  own code.
- **All the code of the core tasks is there**, in
  [notebooks/02_many_telescopes.ipynb](../../notebooks/02_many_telescopes.ipynb). Your part is to look and to explain.
- Background: [docs/many_telescopes.md](../../docs/many_telescopes.md) explains every step with an animation.
- **Where to run.** A laptop is enough, without a GPU. All trainings of C2 together take two to four minutes.

## Set-up and data

Update your clone and install again:

```bash
git switch main
git pull
source .venv/bin/activate
python -m pip install -e ".[analysis,dev]"
python examples/make_telescope_data.py
python -m jupyter lab notebooks/02_many_telescopes.ipynb
```

On Windows the third line is `.venv\Scripts\activate`. The fifth line simulates the muons, once, in a few minutes:

| file | what | used in |
|---|---|---|
| `data/telescopes_test.h5` | 32 telescopes that no network has seen, 300 muons in each | C1, C3 |
| `data/new_telescope_train.h5` | 2000 muons in one more telescope, long and sparse, to learn from | C2 |
| `data/new_telescope_test.h5` | 2000 other muons in the same telescope | C2, C3 |
| `data/tracks_test.h5` | the test muons of stage B | C1, C3 |

You have the last file from stage B; `python examples/make_network_data.py` makes it again. In Jupyter, first save your
own copy of the notebook (File > Save Notebook As, `my_telescopes.ipynb`) and work there.

**What to hand in** is as in [stage B](../stageB_networks/README.md#set-up-and-data): your copy of the notebook, with your
answers below the questions.

## Words

The words of [stage B](../stageB_networks/README.md#words), and these:

| word | meaning |
|---|---|
| from scratch | with random weights, like every new network |
| zero-shot | using a network for something new, without a single new example |
| fine-tuning | going on with the training of a ready network, with a few new examples |
| forgetting | getting worse at the old examples while learning the new ones |
| foundation model | a network trained once on many different examples, to be fine-tuned for new tasks |

---

## C1 Other telescopes (about 1 hour)

<p align="center"><img src="../../docs/img/many_telescopes/one_muon_six_telescopes.gif" width="760" alt="Animation: one muon and its light cross six telescopes with different strings at the same time; every telescope records other pulses">
<br><em>The same muon crosses six telescopes at the same time, and each of them makes another list of pulses.</em></p>

**Goal:** see what happens when a network meets a telescope that it has never seen.

**Data:** the 32 telescopes and the test muons of stage B.

**From the package:** `simulate`, `show_event`, `pretrained`.

**At the meeting.** *Figure:* the errors of both networks in the 32 telescopes (C1.4). *Why:* both networks have seen
100 000 muons. Why does it help to see many telescopes?

**C1.1** *(easy)* One muon, six telescopes. Guess: in which of them is the direction easiest to find, and in which one is
it hardest? Change the direction of the muon. Is the easiest telescope still the same one?

**C1.2** *(easy)* The ready network of stage B has seen only one telescope. How far is it off at home, and how far in the
32 others?

**C1.3** *(easy)* Put the numbers of the easiest and the hardest telescopes into the first cell of C1. What makes a
telescope hard for this network?

**C1.4** *(easy)* A second network has seen the same number of muons, but in 64 different telescopes. Compare the two
networks in the 32 telescopes. Was your guess of C1.1 right?

**Deliverables:** the six telescopes with your guess (C1.1); the errors at home and in the others (C1.2); an easy and a
hard telescope (C1.3); the errors of both networks in the 32 telescopes (C1.4).

**Hints**
- C1.1: all pictures have the same scale, and the dotted frame is the telescope of stage B.
- C1.3: compare the size of the telescopes with the dotted frame.

## C2 A new telescope (about 1 hour)

**Goal:** a new telescope has few muons to learn from. What does experience save?

**Data:** the training and test muons of the new telescope.

**From the package:** `fit` with a ready network, `pulse_attention`.

**At the meeting.** *Figure:* the same event in both networks (C2.4). *Why:* what does the network with experience not
have to learn again?

**C2.1** *(easy)* Look at some events of the new telescope. What makes it so much harder than the telescope of stage B?

**C2.2** *(easy)* How far are the two ready networks off, zero-shot? Does the experience with 64 telescopes help here?

**C2.3** *(easy)* A contest: a new network learns from 2000 muons of the new telescope, the one with experience from
only 300. Guess first: who wins? Then let them learn. Was your guess right?

**C2.4** *(easy)* Look at the same event in both networks after the contest. Which pulses are bright in each of them?

**Deliverables:** one event of the new telescope (C2.1); the two errors, zero-shot (C2.2); the errors of the contest
against the number of epochs (C2.3); the same event in both networks (C2.4).

**Hints**
- C2.1: count the red pulses and the yellow ones.
- C2.3: change the numbers of muons and let them compete again. Does experience still win with 100 muons? And with 30?

## C3 Forgetting (about half an hour)

<p align="center"><img src="../../docs/img/many_telescopes/forgetting.gif" width="760" alt="Animation: two dials with one needle per muon; while the network learns the new telescope, its needles gather around the true direction, and those of the telescope of stage B spread">
<br><em>Every needle is one muon, and straight up means that its direction is right. While the network learns the new
telescope, it forgets the old one.</em></p>

**Goal:** see that learning something new has a price.

**Data:** your network of C2.3 and all test muons.

**At the meeting.** *Figure:* the errors before and after the fine-tuning (C3.1). *Why:* suppose you build a new
telescope, and its first 300 muons arrive. What would you do with them, and what would you be careful about?

**C3.1** *(easy)* Test the fine-tuned network in the other telescopes. What has happened?

**C3.2** *(easy)* Do you have an idea how one could prevent that?

**Deliverables:** the errors before and after in the new telescope, that of stage B and the 32 others (C3.1); your idea
(C3.2).

**Hints**
- C3.1: every needle of the animation is one muon, and straight up means that its direction is right.
- C3.2: what does the network see while it learns the new telescope, and what does it not see?

## CB Bonus

**CB1** *(medium)* Do not forget! Let the network with experience learn from 1000 new and 1000 old muons in turns, one
epoch each, eight times. How good is it now in the new telescope, and how good in that of stage B?

**CB2** *(medium)* Build your own telescope, and send the muon of C1.1 through it.

**Hints**
- CB1: the old muons are in `../data/tracks_train.h5`, and `lr=3e-4` makes the steps smaller.
- CB2: `from nutel.toy import sample_detectors`, then `sample_detectors(1, "default", seed=7)` draws one at random.
