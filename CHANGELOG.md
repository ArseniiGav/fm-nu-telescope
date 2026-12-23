# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.4.0] - 2026-12-23

Stage D: a benchmark in three dimensions.

### Added

- Networks for telescopes in three dimensions: `Transformer(dimensions=3)` and `predict_direction`. Flat networks give
  the same results as before.
- `nutel.nubench`: two small pieces of the benchmark NuBench (`fetch`, `read_events`, `load`), the simple method in
  three dimensions (`linefit`), errors of directions (`opening_angle`, `median_error`), the results of the paper
  (`PAPER`) and pictures from any side (`show_event`).
- `examples/make_nubench_data.py`: fetches the data of stage D.
- `Events.keep_modules` and `Events.string`: the same events in a telescope with only some of its modules or strings.
- Two ready networks for the benchmark, each has learned from a million events: `pretrained("nubench")` in Flower L and
  `pretrained("four-telescopes")` in Triangle, Cluster, Hexagon and Flower XL.
- `docs/nubench.md`: in the files of NuBench the azimuth points to where the neutrino comes from.
- `docs/benchmark.md`: from two dimensions to three, to the benchmark and to a small foundation model, with seven
  animations.
- `notebooks/03_nubench.ipynb`: the code for the tasks of stage D.
- `tasks/stageD_nubench/`: the tasks of stage D, D1 to D4 and the bonus DB, with fixed question IDs.

### Fixed

- `show_event` says so when an event has no pulses.
- `notebooks/02_many_telescopes.ipynb`: C1.4 prints the telescopes of C1.1, also after C1.3 has exchanged them.

## [0.3.0] - 2026-12-23

Stage C: one network for many telescopes.

### Added

- `examples/make_telescope_data.py`: tracks in 32 telescopes and in one large, sparse telescope.
- `docs/many_telescopes.md`: one network for many telescopes, with four animations.
- `notebooks/02_many_telescopes.ipynb`: the code for the tasks of stage C.
- `tasks/stageC_telescopes/`: the tasks of stage C, C1 to C3 and the bonus CB, with fixed question IDs.

## [0.2.0] - 2026-12-23

Stage B: a network learns to read light.

### Added

- `nutel.nets`: a neural network that finds the direction of an event. Pulses as padded tables (`pulse_set`, `pad`), the
  network `Transformer`, where it looks (`pulse_attention`), training (`fit`, `predict_angle`) and networks on disk
  (`save_model`, `load_model`, `pretrained`).
- `nutel.toy.water.show_event`: one event in dark water. Color: the time of a pulse, or red for noise. Brightness:
  how much a network looks at it. Arrows: the true track and the answers.
- `SimData.keep_pulses`: the same events with only some of their pulses.
- `nutel.toy.median_error`: the median angular error of many events.
- `nutel.toy.light_pulses`: the number of pulses with light of every event.
- `examples/make_network_data.py`: training and test tracks for the network.
- Two ready networks, `pretrained("one-telescope")` and `pretrained("64-telescopes")`, and the script that trained them,
  `examples/train_ready_networks.py`.
- `docs/machine_learning.md`: what machine learning is, with seven animations.
- `docs/networks.md`: how a network reads light, with six animations.
- `notebooks/01_networks.ipynb`: the code for the tasks of stage B.
- `tasks/stageB_networks/`: the tasks of stage B, B0 to B3 and the bonus BB, with fixed question IDs.

### Changed

- The task folders carry the topic of their stage: `tasks/stage_a/` is now `tasks/stageA_toy/`.
- README: a roadmap with links to the tasks, a section for every new stage, tables of the presets, the options and the
  data groups, and a section on development.
- The pictures of the README and of `docs/physics.md` in a new look: dark water with glowing pulses. They show the same
  events as before.
- `causal_cleaning` works on all events at once, with the same result.
- README: the roadmap ends with stage D, the open benchmark NuBench.
- American spelling in the README, docs, task sheet, notebook and docstrings; no public names changed.

### Fixed

- GitHub showed a comma in place of the thin spaces of the formulas in the text of the docs and the task sheet.

## [0.1.0] - 2026-10-29

Stage A: the toy "Light in the Deep". Renewed on 2026-12-24 with simpler tasks, a notebook and a page with animations.

### Added

- `nutel.toy`: a two-dimensional neutrino telescope with tracks, starting events, cascades and atmospheric muons,
  Cherenkov emission with stochastic losses, photon transport in torch (absorption, scattering, opaque modules) on
  CPU or CUDA, readout to hits and pulses with jitter, efficiency and noise, and the ladder presets `straight`,
  `absorb`, `scatter`, `full` for water and ice.
- Detector layouts (`line`, `core`, `irregular`, `ragged`, `custom`) and sampled detector families for
  multi-detector data sets.
- HDF5 data format with configuration and provenance, `merge` and noise augmentation; the `nutelsim` command line.
- Analysis helpers: event features, LineFit and charge-based energy, event displays, photon paths and animations.
- `nutel.toy.water.show_photons`: one event with the way of every photon.
- `docs/light.md`: how a telescope sees a neutrino, with seven animations.
- `notebooks/00_light.ipynb`: the code for the tasks of stage A.
- `tasks/stageA_toy/`: the tasks of stage A, A1 to A4 and the bonus AB, with fixed question IDs.
- Documentation, an index of the tasks ([tasks/README.md](tasks/README.md)) and tests.

### Changed on 2026-12-24

- The tasks A1 to A4 and the bonus AB took the place of
  [T0 to T5](https://github.com/ArseniiGav/fm-nu-telescope/blob/9201133/tasks/stageA_toy/README.md). They take one week,
  all the code stands in the notebook, and no data files are needed.
- `show_event` draws a star where a neutrino met a nucleus, and no track for a cascade.
- `examples/make_task_data.py` and `notebooks/00_quickstart.ipynb`, which belonged to the old tasks, are gone.

[Unreleased]: https://github.com/ArseniiGav/fm-nu-telescope/compare/v0.1.0...HEAD
[0.4.0]: https://github.com/ArseniiGav/fm-nu-telescope/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/ArseniiGav/fm-nu-telescope/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/ArseniiGav/fm-nu-telescope/compare/39fb978...v0.2.0
[0.1.0]: https://github.com/ArseniiGav/fm-nu-telescope/releases/tag/v0.1.0
