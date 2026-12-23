# fm-nu-telescope

[![CI](https://github.com/ArseniiGav/fm-nu-telescope/actions/workflows/ci.yml/badge.svg)](https://github.com/ArseniiGav/fm-nu-telescope/actions/workflows/ci.yml)
[![Python 3.10 to 3.14](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13%20%7C%203.14-blue)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

**Foundation models for neutrino telescopes**, built up from first principles. A neutrino telescope records the
Cherenkov light of muons and particle showers with thousands of optical modules on vertical strings in deep water or
ice; reconstructing an event means inferring its direction, energy and type from the times and charges of the pulses.
This project starts with **Light in the Deep**, a two-dimensional neutrino telescope simulated photon by photon, on
which students learn the detector, the physics of the light and the basic reconstruction. It then trains neural networks
on the toy, moves to one network for many detectors that learns a new one from few events (a foundation model), and
finally to the open benchmark NuBench. The repository `fm-nu-telescope` holds the Python package `nutel` (the toy is
`nutel.toy`, its command line `nutelsim`), its documentation and the tasks for the students.

<p align="center">
  <img src="docs/img/muon_in_water.gif" width="640" alt="Animation of one muon event in the toy telescope: the photon paths, the Cherenkov fronts, the hit modules and the noise hits">
  <br>
  <em>A muon (star) crosses the strings and its Cherenkov photons fly out at c/n. Each line is the path of one photon,
  the blue dots are its scatterings, absorbed photons turn gray, and a hit module grows with its charge and takes the
  color of its first pulse time. The crosses are noise hits over the whole 5 µs readout window.</em>
</p>

<p align="center">
  <img src="docs/img/networks/noise_goes_dark.gif" width="794" alt="Animation: one event in the telescope, light of the muon yellow, noise red; while the network learns directions, the red pulses go dark and its arrow turns to the true track; two plots show the falling error and the falling attention on noise">
  <br>
  <em>A neural network learns the directions of muons (stage B). Red is noise, and the brighter a pulse, the more the
  network looks at it. Nobody tells it what noise is: the red lights go out by themselves.</em>
</p>

## Course roadmap

| stage | content | status |
|-------|---------|--------|
| A     | **Light in the Deep**: a muon makes light in the water, and two straight lines tell where it came from; tracks and cascades, sea and ice, energy and direction ([tasks](tasks/stageA_toy/README.md)) | released (0.1.0) |
| B     | **A network learns to read light**: the basics of machine learning, and a transformer that finds the direction of a muon and learns by itself to ignore the noise ([tasks](tasks/stageB_networks/README.md)) | released (0.2.0) |
| C     | **One network for many telescopes**: a foundation model on the toy, trained on many detectors, learns a new one from few events ([tasks](tasks/stageC_telescopes/README.md)) | released (0.3.0) |
| D     | **A benchmark in three dimensions**: the same network with events of NuBench, the open benchmark for neutrino telescopes ([arXiv:2511.13111](https://arxiv.org/abs/2511.13111)), compared with four networks of researchers, and a small foundation model: one network for many telescopes ([tasks](tasks/stageD_nubench/README.md)) | released (0.4.0) |

The index of the tasks, with the documentation and the guided notebook of every stage, is
[tasks/README.md](tasks/README.md).

## The toy telescope

<p align="center">
  <img src="docs/img/detector.png" width="640" alt="Sketch of the toy telescope: eight strings of twelve optical modules in a vertical plane, a muon track with its two Cherenkov rays">
</p>

A vertical slice of water (or ice) holds 8 strings of 12 optical modules, 50 m apart horizontally and 20 m vertically.
Four kinds of events cross it: through-going muons, starting tracks (a $\nu_\mu$ interaction inside the detector: a
shower plus a muon), showers (cascades) and down-going atmospheric muons. A muon emits Cherenkov light at
$\cos\theta_c = 1/n$ to its direction, two rays in the plane, plus bursts of light from stochastic energy losses, and
may stop when it runs out of energy; a cascade emits around the Cherenkov angle with a wide spread. Every photon is
tracked until it is absorbed, escapes or hits a module; scattering is forward-peaked. The modules record hits with a
time jitter, efficiency and noise, merged into pulses. Absorption, scattering, stochastic losses and the readout effects
are switched on step by step along a ladder of presets (`straight`, `absorb`, `scatter`, `full`). The model, with all
equations and derivations, is in [docs/physics.md](docs/physics.md), the literature behind the defaults in
[docs/references.md](docs/references.md).

| parameter                              | default (`full`, water)                                   |
|----------------------------------------|-----------------------------------------------------------|
| detector                               | 8 strings x 12 modules, $d_s$ = 50 m, $d_m$ = 20 m, module radius 0.5 m |
| medium: water / ice                    | $n$ = 1.35 / 1.32, $\lambda_a$ = 60 / 100 m, $\lambda_\mathrm{eff}$ = 300 / 25 m, $g$ = 0.8 |
| track light                            | 1.75 photons per meter (about 30 detected photons in a median event), Cherenkov angle spread 1° |
| cascade light                          | as 5 m of track per GeV, angular profile of electromagnetic showers (Rädel and Wiebusch) |
| muon energy loss                       | ionization 0.25 GeV/m; bursts $dN/(dx\ dv) = b/v$, $b = 3.3 \times 10^{-4}$ /m, $v \ge 10^{-3}$ |
| readout                                | efficiency 1, jitter 1 ns, noise 50 kHz (water) / 0.5 kHz (ice) per module, window 5 µs, pulses merged within 3.5 ns |
| event types                            | track 40 %, starting 20 %, cascade 20 %, atmospheric 20 % |
| energies (log-uniform)                 | tracks $10^2$-$10^4$ GeV, starting tracks ($E_\nu$) $10^2$-$10^3$ GeV, cascades $10$-$10^3$ GeV, atmospheric $10^2$-$10^3$ GeV |
| angles                                 | isotropic; atmospheric muons down-going with the zenith distribution at 2 km water equivalent |

## Installation

Python 3.10 or newer on Linux, macOS or Windows; a laptop is enough (CPU only, no GPU needed).

```bash
git clone https://github.com/ArseniiGav/fm-nu-telescope.git
cd fm-nu-telescope
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[analysis,dev]"
python -m pytest                                 # fast tests (the "deselected" ones are the slow tests)
python -m ipykernel install --user --name fm-nu-telescope --display-name "Python (fm-nu-telescope)"
```

The last line registers the environment as the Jupyter kernel that the notebooks use. Windows, a smaller CPU-only
PyTorch, GPUs, Intel Macs, `uv`, clusters and common problems: [docs/install.md](docs/install.md).

## Quick start

On the command line (`python -m nutel.toy` works the same way):

```bash
nutelsim presets                                     # the physics ladder, the media and the defaults
nutelsim generate -n 10000 --seed 1                  # -> data/toy_full_water_n10000_seed1.h5
nutelsim generate --preset scatter --medium ice -n 2000 --seed 2 --save-paths 5
nutelsim info data/toy_full_water_n10000_seed1.h5    # detectors, configuration, provenance
nutelsim display data/toy_full_water_n10000_seed1.h5 -i 0 -o event0.png
nutelsim generate --help                             # every option
```

In Python:

```python
from nutel.toy import event_features, generate, load, preset, save

data = generate(10_000, config=preset("full", medium="water"), seed=1)
save(data, "data/toy.h5")
data = load("data/toy.h5")

data.truth.type, data.truth.angle, data.truth.energy  # true event parameters, [10000]
data.pulses.offset, data.pulses.t, data.pulses.charge  # pulses of all events; event i: offset[i]:offset[i + 1]
data.geometry(0).positions  # module positions of the detector of event 0, [96, 2]
features = event_features(data)  # hand-made features, one value per event
```

[examples/quickstart.py](examples/quickstart.py) is a complete short script, and
[notebooks/00_light.ipynb](notebooks/00_light.ipynb) a first look at the telescope with many pictures.

## Physics presets and options

The presets form a cumulative physics ladder: each one switches on more of the physics.

| preset           | absorption | scattering | stochastic losses | readout effects (jitter, noise) |
|------------------|------------|------------|-------------------|---------------------------------|
| `straight`       | off        | off        | off               | off                             |
| `absorb`         | on         | off        | off               | off                             |
| `scatter`        | on         | on         | off               | off                             |
| `full` (default) | on         | on         | on                | on                              |

The medium, `water` (default) or `ice`, is a separate choice. Every parameter can be changed on top of a preset: on the
command line (`--preset scatter --medium ice --n-strings 16`) or in Python with the same names (`preset("scatter",
medium="ice", n_strings=16)`).

| group     | options of `nutelsim generate`                                                                             |
|-----------|------------------------------------------------------------------------------------------------------------|
| detector  | `--layout {line,core,irregular,ragged}`, `--n-strings`, `--modules-per-string`, `--string-spacing`, `--module-spacing`, `--module-radius` |
| medium    | `--refractive-index`, `--absorption-length`, `--scattering-length-eff`, `--g`                              |
| physics   | `--absorption/--no-absorption`, `--scattering/--no-scattering`, `--stochastic/--no-stochastic`             |
| light     | `--track-yield`, `--photon-statistics {poisson,fixed}`, `--cherenkov-spread`                               |
| readout   | `--efficiency`, `--time-jitter`, `--noise-rate` (Hz per module), `--window START END`, `--merge-window`    |
| prior     | `--type-fractions`, `--event-type {track,starting,cascade,atmospheric}`, `--track-energy-range MIN MAX`, `--fixed-angle ANGLE`, `--fixed-vertex X Z`, `--fixed-energy E` |
| run       | `--preset`, `--medium {water,ice}`, `-n`, `--seed`, `--device`, `-o`, `--overwrite`, `--level {hits,pulses,both}`, `--save-paths K`, `-v`/`-q` |

`nutelsim generate --help` lists every option, and [docs/physics.md](docs/physics.md#presets-the-physics-ladder) explains
them.

## Many detectors

`nutelsim generate --family default --n-geometries 16` samples 16 detectors (layout, spacings, module size, medium
between water and ice, noise, efficiency, jitter) and spreads the events over them; every event carries its
`geometry_index` and every pulse its position in meters, so one model can read every layout. `nutelsim family --n 16
-o family.png` draws the sampled detectors, and the `tridentlike` family gives large, sparse, irregular detectors.

## Data format

One HDF5 file per run. The configuration and the provenance (seed, device, versions, creation time, command line) are
stored as attributes of the file.

| group         | content                                                                                          |
|---------------|--------------------------------------------------------------------------------------------------|
| `/truth`      | type, direction, position, time and energy of every event                                        |
| `/pulses`     | the pulses of every event: module, position, time, charge                                        |
| `/hits`       | every single hit (left out with `--level pulses`)                                                |
| `/photons`    | photon bookkeeping per event: emitted, detected, absorbed, escaped; noise                         |
| `/bursts`     | stochastic energy losses of the muons                                                            |
| `/paths`      | optional (`--save-paths K`): photon paths of the first K events                                  |
| `/geometries` | the detectors: module positions, medium, readout                                                 |

The hits and the pulses mirror the two levels of NuBench. Types, shapes, units and reading examples are in
[docs/data_format.md](docs/data_format.md).

## Tasks

One directory per stage, indexed in [tasks/README.md](tasks/README.md):

- Stage A, [tasks/stageA_toy/](tasks/stageA_toy/README.md): how a muon makes light (A1), what the water does with it (A2),
  what an event was (A3) and where it came from (A4), plus the bonus tasks AB1 and AB2. The notebook simulates all events
  itself.
- Stage B, [tasks/stageB_networks/](tasks/stageB_networks/README.md): what machine learning is (B0), an event as a list of
  pulses and the number to beat (B1), a network that learns directions (B2), and what it looks at (B3), plus the bonus
  tasks BB1 and BB2. The data can be made with `python examples/make_network_data.py`.
- Stage C, [tasks/stageC_telescopes/](tasks/stageC_telescopes/README.md): what a network does in telescopes that it has
  never seen (C1), how it learns a new one from few muons (C2) and forgets the others (C3), plus the bonus tasks CB1 and
  CB2. The data can be made with `python examples/make_telescope_data.py`.
- Stage D, [tasks/stageD_nubench/](tasks/stageD_nubench/README.md): events of the benchmark NuBench (D1), the same
  network with one dimension more (D2), its place among the networks of the paper (D3), and one network for many
  telescopes (D4), plus the bonus tasks DB1 and DB2. The data can be fetched with
  `python examples/make_nubench_data.py`.

## Stage A: Light in the Deep

A muon flies through the telescope and makes light. On its way through the water most of this light gets lost, some of it
is scattered, and noise joins it. The students follow single photons, compare the sea with ice, tell tracks from
cascades, read the energy of a cascade off its light, and find the direction of a muon with two straight lines. All events
are simulated in the notebook, in seconds.

<p align="center">
  <img src="docs/img/light/four_waters.gif" width="794" alt="Animation: the same muon in four telescopes; in clear water its photons fly on straight, with absorption most of them end on the way, with scattering some of them turn, and with noise red modules flash at random">
  <br>
  <em>The same muon four times. Every dot is a photon. From picture to picture one thing more happens: first nothing, then
  the water absorbs light, then it scatters light, and in the end there is noise (red).</em>
</p>

- [docs/light.md](docs/light.md): how a telescope sees a neutrino, step by step with animations;
  [docs/physics.md](docs/physics.md): the whole model with its formulas
- [notebooks/00_light.ipynb](notebooks/00_light.ipynb): the code of the core tasks
- [tasks/stageA_toy/](tasks/stageA_toy/README.md): the tasks A1 to A4 and the bonus AB

```python
import numpy as np

from nutel.toy import linefit, preset, simulate
from nutel.toy.water import show_event, show_photons

muon = {"type": "track", "angle": np.radians(-30), "x0": 0, "z0": 0, "t0": 1500, "energy": 1000}
event = simulate(muon, config=preset("full", noise_rate=0), seed=136, save_paths=1)  # a quiet night: without noise
show_photons(event, 0)  # the way of every photon
p = event.pulses
arrow = linefit(p.x, p.z, p.t, p.charge)  # the simple method: two straight lines
show_event(event, 0, truth=True, directions={"simple method": arrow.angle})
```

## Stage B: a network learns to read light

The stage starts from zero: on a single string of the telescope the students see what a model, a loss, a training,
overfitting and hyperparameters are. Then a transformer gets the list of pulses of an event and learns to find the
direction of the muon, from examples whose direction is known. Nobody tells it which pulses are noise: it learns by itself
to ignore them. The subpackage `nutel.nets` (PyTorch) holds the network, its training, and a look at its attention.

- [docs/machine_learning.md](docs/machine_learning.md): what machine learning is, with an animation for every step
- [docs/networks.md](docs/networks.md): how a network reads light, step by step with animations
- [notebooks/01_networks.ipynb](notebooks/01_networks.ipynb): the code of the core tasks
- [examples/make_network_data.py](examples/make_network_data.py): the data of the tasks;
  [examples/train_ready_networks.py](examples/train_ready_networks.py): how the ready networks were trained
- [tasks/stageB_networks/](tasks/stageB_networks/README.md): the tasks B0 to B3 and the bonus BB

```python
from nutel.nets import Transformer, fit, predict_angle, pulse_attention, pulse_set
from nutel.toy import load, median_error
from nutel.toy.water import show_event

training, test = load("data/tracks_train.h5"), load("data/tracks_test.h5")
network = Transformer()
fit(network, pulse_set(training)[:10_000], epochs=5)  # one to two minutes on a laptop
angle = predict_angle(network, pulse_set(test))
print(median_error(angle, test.truth.angle), "degrees off")  # half of the events are better
show_event(test, 10, noise=True, brightness=pulse_attention(network, test, 10))  # what it looks at
```

## Stage C: one network for many telescopes

No two telescopes are alike. A network that has learned in one of them gets worse in others, and one that has seen many
telescopes does better there. When a new telescope arrives, a network with experience learns from 300 muons more than a
new network from 2000. This is the idea of a foundation model.

<p align="center">
  <img src="docs/img/many_telescopes/experience.gif" width="794" alt="Animation: the same event of a new telescope in two networks that learn from the same 1000 muons; in the network from scratch all pulses stay equally dim, in the one with experience the light of the muon glows and the noise goes dark; two plots compare their errors and their attention on noise">
  <br>
  <em>Two networks learn from the same 1000 muons of a new telescope. The one with experience from other telescopes
  finds the light of the muon among the noise. The new one still looks at everything alike.</em>
</p>

- [docs/many_telescopes.md](docs/many_telescopes.md): from one telescope to many, step by step with animations
- [notebooks/02_many_telescopes.ipynb](notebooks/02_many_telescopes.ipynb): the code of the core tasks
- [examples/make_telescope_data.py](examples/make_telescope_data.py): the data of the tasks
- [tasks/stageC_telescopes/](tasks/stageC_telescopes/README.md): the tasks C1 to C3 and the bonus CB

```python
from nutel.nets import fit, predict_angle, pretrained, pulse_set
from nutel.toy import load, median_error

muons, test = load("data/new_telescope_train.h5"), load("data/new_telescope_test.h5")
network = pretrained("64-telescopes")  # it has seen 64 other telescopes, but not this one
fit(network, pulse_set(muons)[:300], epochs=10)  # fine-tuning: it goes on from what it knows
print(median_error(predict_angle(network, pulse_set(test)), test.truth.angle), "degrees off")
```

## Stage D: a benchmark in three dimensions

Real telescopes have three dimensions, and many groups work on the same question. NuBench is an open benchmark: the same
events and the same test for everybody. The network of stage B needs only one number more per pulse to read these
events, and its error can be compared with those of four networks from the paper. At the end stands a small foundation
model: a network that has learned in four telescopes of the benchmark learns a fifth one better than a network that
learns the same events from scratch. The subpackage `nutel.nubench` fetches a small piece of the benchmark, reads it and
draws its events.

<p align="center">
  <img src="docs/img/benchmark/a_new_telescope.gif" width="794" alt="Animation: two networks look for directions in five telescopes, one target for each; the dots of the specialist lie near the middle only in its own telescope, those of the network with experience in all five">
  <br>
  <em>Every dot is one neutrino above 1000 GeV that made a muon, and the middle is the right direction. The first network
  has learned only in Flower L and gets lost elsewhere. The second one has learned in the four others, and it also finds
  its way in Flower L. Dots on the edge are more than 45° off.</em>
</p>

- [docs/benchmark.md](docs/benchmark.md): from two dimensions to three, step by step with animations;
  [docs/nubench.md](docs/nubench.md): the benchmark in one page
- [notebooks/03_nubench.ipynb](notebooks/03_nubench.ipynb): the code of the core tasks
- [examples/make_nubench_data.py](examples/make_nubench_data.py): fetches the data of the tasks (187 MB)
- [tasks/stageD_nubench/](tasks/stageD_nubench/README.md): the tasks D1 to D4 and the bonus DB

```python
from nutel.nets import Transformer, fit, predict_direction, pulse_set
from nutel.nubench import load, median_error, show_event

training, test = load("data/nubench_train.h5"), load("data/nubench_test.h5")
network = Transformer(dimensions=3)  # x, y, z, time and charge go in, an arrow in space comes out
fit(network, pulse_set(training)[:20_000], epochs=5)  # two to four minutes on a laptop
direction = predict_direction(network, pulse_set(test))
print(median_error(direction, test.truth.direction), "degrees off")
show_event(test, 10, view=60, truth=True, directions={"network": direction[10]})  # seen from the side at 60 degrees
```

## Development

`python -m pytest` runs the fast tests, `python -m pytest -m slow` the slow ones, and `pre-commit run --all-files` the
lint and format checks (install the hooks once with `pre-commit install`). Continuous integration runs all of this on
Linux (Python 3.10 to 3.14), macOS and Windows. Large data sets on a cluster:
[examples/cluster](examples/cluster/README.md); changes between versions: [CHANGELOG.md](CHANGELOG.md).

## Citation

If you use this material, please cite it as described in [CITATION.cff](CITATION.cff) (GitHub shows it under "Cite
this repository").

## License

[MIT](LICENSE)
