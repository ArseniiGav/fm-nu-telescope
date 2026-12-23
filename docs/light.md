# How a telescope sees a neutrino

This page explains stage A with pictures: how a muon makes light, what happens to the light on its way, and how one
finds out what flew there and where it came from. The tasks are in [tasks/stageA_toy/](../tasks/stageA_toy/README.md).
All events come from the simulation of the package `nutel.toy`, and [physics.md](physics.md) has its formulas.

## A telescope in the dark

<p align="center"><img src="img/muon_in_water.gif" width="640" alt="Animation: a muon crosses the telescope, its photons fly out as lines, many of them end in the water, and modules that catch some of them light up"></p>

**Light sensors on strings.** Deep in the sea it is completely dark. There hang long **strings** with light sensors,
the **optical modules**. All of them together are a **neutrino telescope**. Ours is small and flat: eight strings with
twelve modules each. A real one is much larger. IceCube, in the ice of the South Pole, has more than 5000 modules in a
cubic kilometer.

A **neutrino** is a particle that flies through nearly everything. Nobody can see it. But now and then a neutrino
meets a nucleus of the water and makes a **muon**, and a muon leaves light behind (the lines). A module that catches
light records a **pulse**: its place, the time and the **charge**, a number for the amount of light. All pulses of one
particle are an **event**.

## Faster than light in water

<p align="center"><img src="img/light/front.gif" width="760" alt="Animation: two particles fly to the right and send out circles of light; the slow one stays inside its circles, the muon leaves them behind, and they add up to two straight lines, the light front"></p>

**Why a muon shines.** In empty space nothing is faster than light. Light flies 30 cm in a **nanosecond** (ns), a
billionth of a second. In water it is slower, only 22 cm in a nanosecond. The muon goes on with almost 30 cm. So it is
faster than light in water.

Both particles in the picture send out waves of light all the time. The slow one stays behind its waves. They run away
in all directions, and one sees nothing. The muon overtakes its waves, and along two lines all of them add up. This is
the **light front**, and its light is called **Cherenkov light**. A fast boat does the same with water: it pulls a bow
wave behind it. In three dimensions the front is a cone.

## What the water does

<p align="center"><img src="img/light/four_waters.gif" width="760" alt="Animation: the same muon in four telescopes; in clear water its photons fly on straight, with absorption most of them end on the way, with scattering some of them turn, and with noise red modules flash at random"></p>

**The same muon four times.** Every dot is a **photon**, the smallest portion of light, and at the end you see their
whole ways. The muon has sent out 1109 photons in this simulation.

1. In clear water nothing stops them. The modules catch 125, and the others fly out of the telescope.
2. **Absorption**: the water swallows photons, half of them within about 40 m. Only 44 reach a module.
3. **Scattering**: a photon is turned to another direction, once or several times. Still 43 reach a module, but 18 of
   them after a detour, and so they come late.
4. **Noise**: sea water glows a little by itself, because of its salt and of small living things in it. So modules
   also record pulses at random times that have nothing to do with the muon (red).

A real telescope has only the glowing modules. It cannot see the ways of the photons, nor which pulses are noise.

## In the sea and in ice

<p align="center"><img src="img/light/sea_and_ice.gif" width="760" alt="Animation: a muon flies up next to a telescope in the sea and next to one in ice; in the sea its light crosses the strings as a sharp front, in ice it spreads like a cloud; a plot shows that the light in ice comes hundreds of nanoseconds late"></p>

**Two places for a telescope.** KM3NeT hangs in the Mediterranean Sea, IceCube is frozen into the ice of the South
Pole. In ice a photon is scattered again and again. It wanders around instead of flying straight, so the light arrives
late. At the marked string it is typically 400 ns late in ice, but only 7 ns in the sea. (For the plot the muon was
much brighter than in the picture.)

But ice has two advantages. It swallows less light: half of the photons fly about 70 m, and in the sea only about 40
m. So more light arrives, but late. And it hardly glows: in our simulation every event in the sea has about 24 pulses
of noise, and in ice only one event in five has any.

## Track or cascade

<p align="center"><img src="img/light/track_and_cascade.gif" width="760" alt="Animation: two invisible neutrinos hit the water; the first one makes a muon, whose light appears module by module along a long track, the second one a cascade, whose light appears around one place"></p>

**Two kinds of events.** At the stars two neutrinos meet a nucleus. The first one makes a muon, which flies on for
hundreds of meters. Its light appears along a line, from yellow (early) to violet (late). This is a **track**. The
second one makes no muon. It leaves only a **cascade**, a shower of particles that ends after a few meters. All its
light comes from one place and spreads like a ball. The ball is not the same on all sides, because most of the light
flies forward.

## More energy, more light

<p align="center"><img src="img/light/more_energy.gif" width="760" alt="Animation: a cascade with more and more energy lights up more and more modules, and a plot with two logarithmic axes shows that the number of photons grows evenly with the energy"></p>

**Light tells the energy.** The energy of particles is counted in **GeV**. A proton at rest has about 1 GeV. The more
energy a cascade has, the more particles are in its shower, and all of them make light. With ten times the energy it
leaves ten times the light. So one can count the photons and read the energy off the plot.

It is not that simple, though. A cascade next to a string leaves more light in the modules than one between two
strings. At the edge of the telescope much of the light flies out into the dark. And a muon takes most of its energy
along when it leaves the telescope.

## Two straight lines

<p align="center"><img src="img/light/two_lines.gif" width="760" alt="Animation: a muon crosses the telescope; every pulse adds a point to two plots, left-right against time and up-down against time; then a straight line goes through each plot, and their slopes make an arrow that lies close to the true track"></p>

**The simple method.** Where did the muon come from? Take every pulse and draw its place against its time, once
left-right and once up-down. Then draw the best straight line through each plot. The first slope tells how fast the
light moves to the right, the second one how fast it moves up. Together they make an arrow. This method is called
**LineFit**.

The arrow cannot be exact, because the pulses do not lie on the track. The light flies away to the sides, and the
farther it has to go, the later it comes. If a muon touches only a corner of the telescope, the arrow follows the
light that spreads from there, and not the muon.

## Up or down

<p align="center"><img src="img/light/up_or_down.gif" width="760" alt="Animation: the Earth with a telescope below its surface; muons from the air come only from above and end after a short way, neutrinos fly through the whole Earth; a dial collects the directions in the telescope"></p>

**Why the telescope looks down.** Particles from space hit the air all the time and make muons there. These muons end
after a few kilometers of water or rock, so they come only from above. For one neutrino up to a million of them arrive
([read more](#read-more)). A neutrino, however, flies through the whole Earth. So if a muon comes from below, it must
have been made by a neutrino. The Earth is the filter of the telescope.

This is why the direction must be right. If only one of 100 muons from the air seems to come from below, this already
makes 10 000 wrong ones for each neutrino. In [stage B](../tasks/stageB_networks/README.md) a network learns to find
directions, even with noise.

## In the package

| function | what it does |
|---|---|
| `simulate(particles, config=..., seed=1)` | simulates particles that you describe |
| `generate(2000, config=..., seed=1)` | simulates particles with random places, directions and energies |
| `preset("full", medium="ice", noise_rate=0)` | the settings of a simulation; every number can be changed |
| `show_event(data, i)` | draws an event (in `nutel.toy.water`) |
| `show_photons(data, i)` | draws an event with the ways of its photons (in `nutel.toy.water`) |
| `time_residuals(data)` | how much later than on the straight way the light has come [ns] |
| `linefit_events(offset, x, z, t, charge)` | the simple method for many events |
| `median_error(angle, truth)` | the typical angular error [degrees] |

The data of an event are explained in [data_format.md](data_format.md).

## Read more

- [IceCube](https://icecube.wisc.edu/science/icecube/) and [KM3NeT](https://www.km3net.org/about-km3net/): two real
  telescopes, one in the ice and one in the sea.
- M. Ahlers, K. Helbing, C. Pérez de los Heros, "Probing Particle Physics with IceCube",
  [arXiv:1806.05696](https://arxiv.org/abs/1806.05696) (2018): how IceCube works. Section 3.3 compares the muons from
  the air with the neutrinos.
