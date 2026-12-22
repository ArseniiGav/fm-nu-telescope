# Tasks: one network for many telescopes

In stage B a network learned to read the light of one telescope. But there are many telescopes in the world, and no two
are alike. Must a network start from zero every time? In this stage you find out what it can take along.

<p align="center"><img src="../../docs/img/many_telescopes/experience.gif" width="760" alt="Animation: the same event of a new telescope in two networks that learn from the same 1000 muons; in the network from scratch all pulses stay equally dim, in the one with experience the light of the muon glows and the noise goes dark"></p>

- **One week, one meeting, about three hours.** You need no GPU.
- **All the code is there**, in [notebooks/02_many_telescopes.ipynb](../../notebooks/02_many_telescopes.ipynb). Run a
  cell, look at the picture, change the number marked with "change me", run it again.
- **Your part is to look and to explain.** Answer in your own words, in the notebook, right below the questions. Two or
  three sentences are enough.
- [docs/many_telescopes.md](../../docs/many_telescopes.md) explains every step with a picture.

## Set-up (10 minutes)

In the folder of the repository:

```bash
git switch main
git pull
source .venv/bin/activate
python -m pip install -e ".[analysis,dev]"
python examples/make_telescope_data.py
python -m jupyter lab notebooks/02_many_telescopes.ipynb
```

On Windows the third line is `.venv\Scripts\activate`. The fifth line simulates the muons, once, in a few minutes; the
data of stage B are used too. In Jupyter, first save your own copy (File > Save Notebook As, `my_telescopes.ipynb`) and
work there.

## Words

The words of [stage B](../stageB_networks/README.md#words), and these:

| word | meaning |
|---|---|
| from scratch | with random weights, like every new network |
| zero-shot | using a network for something new, without a single new example |
| fine-tuning | going on with the training of a ready network, with a few new examples |
| forgetting | getting worse at the old examples while learning the new ones |
| foundation model | a network trained once on many different examples, to be fine-tuned for new tasks |

## C1 One muon, six telescopes

<p align="center"><img src="../../docs/img/many_telescopes/one_muon_six_telescopes.gif" width="760" alt="Animation: one muon and its light cross six telescopes with different strings at the same time; every telescope records other pulses"></p>

- **(a)** Guess: in which of the six telescopes is the direction easiest to find, and in which one is it hardest? Why?
- **(b)** Change the direction of the muon. Is the easiest telescope still the same one?

## C2 A foreign telescope

The ready network of stage B has seen only one telescope.

- **(a)** How far is it off at home, and how far in the 32 other telescopes?
- **(b)** Put the numbers of the easiest and the hardest telescopes into the first cell of C1. What makes a telescope hard
  for this network?

## C3 A network with experience

A second network has seen the same number of muons, but in 64 different telescopes.

- **(a)** Compare the two networks in the 32 telescopes. Was your guess of C1 right?
- **(b)** Both networks have seen 100 000 muons. Why does it help to see many telescopes?

## C4 A very different telescope

- **(a)** Look at some events of the new telescope. What makes it so much harder than the telescope of stage B?
- **(b)** How far are the two networks off, zero-shot? Does the experience with 64 telescopes help here?

## C5 A contest

A new network learns from 2000 muons of the new telescope. The one with experience gets only 300.

- **(a)** Guess first: who wins? Then let them learn. Was your guess right?
- **(b)** Look at the same event in both networks. What does the network with experience not have to learn again?

## C6 And the others?

- **(a)** Test the fine-tuned network in the other telescopes. What has happened?
- **(b)** Do you have an idea how one could prevent that?

## At the meeting

Bring your notebook and the two pictures of C5. Explain them in your own words. Then we discuss together: suppose you
build a new telescope, and its first 300 muons arrive. What would you do with them, and what would you be careful about?

## Bonus

- **CB1** Do not forget! Load `../data/tracks_train.h5`, the training muons of stage B. Let the network with experience
  learn from 1000 new and 1000 old muons in turns, one epoch each, and repeat this eight times with `lr=3e-4`. How good is
  it now in the new telescope, and how good in that of stage B?
- **CB2** Build your own telescope: `from nutel.toy import sample_detectors`, then `sample_detectors(1, "default", seed=7)`
  draws one at random. Send the muon of C1 through it.
