# Tasks: Light in the Deep

Deep in the sea hang long strings with light sensors. They wait for neutrinos, particles that nobody can see. But now
and then a neutrino makes something in the water that shines. In this stage you send particles through a small, flat
telescope in your computer. You follow their light, and you find out what they were and where they came from.

<p align="center"><img src="../../docs/img/muon_in_water.gif" width="640" alt="Animation: a muon crosses the telescope, its photons fly out as lines, many of them end in the water, and modules that catch some of them light up">
<br><em>A muon (star) crosses the telescope. Every line is the way of one photon, and a module that catches light begins
to glow. Red crosses are noise.</em></p>

- **Core tasks:** A1 to A4 (about 4 hours). **Bonus:** AB.
- **One week, one meeting.** For every section, be ready to explain its figure in your own words and to answer its
  "why" question (both are named under the section title).
- The question IDs (A1.1, A1.2, ...) are fixed: we go through the answers by ID together.
- **Levels.** *easy*: run a given cell, change a number, say what you see. *medium*: a few lines of your own code.
- **All the code of the core tasks is there**, in [notebooks/00_light.ipynb](../../notebooks/00_light.ipynb). Your
  part is to look and to explain.
- Background: [docs/light.md](../../docs/light.md) explains every step with an animation. All formulas of the
  simulation are in [docs/physics.md](../../docs/physics.md), but you do not need them here.
- **Where to run.** A laptop is enough, without a GPU. Most cells take a few seconds, the longest ones about half a
  minute.

## Set-up

You need Python 3.10 or newer and git. Then, in a terminal:

```bash
git clone https://github.com/ArseniiGav/fm-nu-telescope.git
cd fm-nu-telescope
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[analysis,dev]"
python -m ipykernel install --user --name fm-nu-telescope --display-name "Python (fm-nu-telescope)"
python -m jupyter lab notebooks/00_light.ipynb
```

On Windows the third line begins with `python`, and the fourth one is `.venv\Scripts\activate`. The fifth line
installs the small version of PyTorch, without support for GPUs. If something does not work, look at the list of
common problems in [docs/install.md](../../docs/install.md#common-problems).

There is no data to fetch: the notebook simulates all events itself. In Jupyter, first save your own copy of the
notebook (File > Save Notebook As, `my_light.ipynb`) and work there. Every run of a cell replaces its last picture. If
you want to keep it, copy the cell before you change the number (click next to the cell, press C, then V).

**What to hand in:** your copy of the notebook, with your answers below the questions. Two or three sentences per
question are enough.

## Words

The particles and the telescope:

| word | meaning |
|---|---|
| neutrino | a particle that flies through nearly everything, even through the whole Earth. Nobody can see it |
| nucleus | the core of an atom. Now and then a neutrino meets one in the water, and then it leaves something to see |
| muon | a fast particle that emits light in water. Some neutrinos make one when they meet a nucleus |
| track | the long trace of light that a muon leaves |
| cascade | a short shower of particles, which leaves a ball of light. Other neutrinos make only this |
| atmospheric muon | a muon from the air. Particles from space (cosmic rays) make it high above us |
| neutrino telescope | light sensors in deep water or ice |
| optical module | one of the light sensors; many of them hang on a string |
| pulse | one signal of a module: where, when, how much light (charge) |
| event | all pulses that one particle leaves in the telescope |
| noise | pulses that do not come from the particle |
| energy | how much energy a particle has, in GeV. A proton at rest has about 1 GeV |
| simulation | the computer plays nature. Here it follows every single photon |
| reconstruction | to find out from the pulses what flew there: its kind, its energy, its direction |

The light and the direction:

| word | meaning |
|---|---|
| photon | the smallest portion of light |
| Cherenkov light | the light of a particle that is faster than light in water |
| absorption | the water swallows a photon |
| scattering | a photon is turned to another direction on its way |
| nanosecond (ns) | a billionth of a second. In one nanosecond light flies 30 cm in empty space |
| direction | an angle: 0° is to the right, 90° straight up, −90° straight down |
| simple method (LineFit) | two straight lines: left-right against time, and up-down against time. Their slopes give the direction |
| angular error | the angle between the true and the found direction |
| typically 7° off | half of the events are better than 7°, half are worse (the median) |

---

## A1 A muon makes light (about 1 hour)

<p align="center"><img src="../../docs/img/light/front.gif" width="760" alt="Animation: two particles fly to the right and send out circles of light; the slow one stays inside its circles, the muon leaves them behind, and they add up to two straight lines, the light front">
<br><em>Both particles send out waves of light all the time. The slow one stays behind its waves. The muon is faster than
light in water. It overtakes its waves, and they add up to a front, like the bow wave of a boat.</em></p>

**Goal:** see what a muon leaves in the telescope, and why its light travels as a front.

**Data:** none. You choose the muon, and the computer simulates it.

**From the package:** `simulate`, `show_event`, `show_photons`.

**At the meeting.** *Figure:* the race between the muon and the light (A1.3). *Why:* why does the light of a muon
travel as a front, like the bow wave of a boat?

**A1.1** *(easy)* Let a muon fly through the telescope, and change its direction a few times. How do the colors tell
where it came from?

**A1.2** *(easy)* How many photons has the muon sent out, and how many of them has the telescope caught? Where have
the others gone?

**A1.3** *(easy)* A race: a muon and a flash of light start at the same place and at the same time. How far does each
of them get in 500 ns? Who is faster?

**Deliverables:** three muons with their directions (A1.1); the two numbers of photons (A1.2); the two distances
(A1.3).

**Hints**
- A1.1: the color of a pulse is its time. Yellow pulses come first, violet ones last.
- A1.2: the numbers stand above the picture. Every gray line ends where its photon has ended.
- A1.3: find 500 ns on the lower axis, go up to each of the lines, and read the distance on the left.

## A2 The way of the light (about 1 hour)

<p align="center"><img src="../../docs/img/light/four_waters.gif" width="760" alt="Animation: the same muon in four telescopes; in clear water its photons fly on straight, with absorption most of them end on the way, with scattering some of them turn, and with noise red modules flash at random">
<br><em>The same muon four times. Every dot is a photon, and at the end you see their whole ways. From telescope to
telescope one thing more happens: first nothing, then the water absorbs light, then it scatters light, and in the end
there is noise (red).</em></p>

<p align="center"><img src="../../docs/img/light/sea_and_ice.gif" width="760" alt="Animation: a muon flies up next to a telescope in the sea and next to one in ice; in the sea its light crosses the strings as a sharp front, in ice it spreads like a cloud; a plot shows that the light in ice comes hundreds of nanoseconds late">
<br><em>A muon flies up next to a telescope. In the sea its light crosses the strings as a front. In ice it is scattered again
and again. The plot shows how late it comes to the marked string.</em></p>

**Goal:** see what happens to the light between the muon and the modules, in the sea and in the ice.

**Data:** a muon that you choose, and a very bright one next to the telescope.

**From the package:** `preset`, `show_photons`, `time_residuals`.

**At the meeting.** *Figure:* the light and its delay at four strings (A2.3, A2.4). *Why:* why is light that comes
late worse for us than light that never comes?

**A2.1** *(easy)* The same muon four times, and every time one thing more happens. What do absorption, scattering and
noise change in the picture?

**A2.2** *(easy)* Some telescopes hang in the sea, others in the ice of the South Pole. Compare the two pictures: what
is different for the photons, and what for the noise?

**A2.3** *(easy)* A very bright muon flies straight up next to the telescope. How much of its light is left from one
string to the next? How far apart would you hang the strings?

**A2.4** *(easy)* How late does the light come, in the sea and in ice? Where would you build your telescope? Name one
advantage of each place.

**Deliverables:** the four pictures with one sentence each (A2.1); the differences between sea and ice (A2.2); the
light and the delay at the four strings (A2.3, A2.4); your choice (A2.4).

**Hints**
- A2.1: count the yellow modules and look at the shape of the lines.
- A2.3: divide the light of each string by that of the string before. Strings that hang farther apart see less light,
  but they watch more water and meet more muons.
- A2.4: the delay is the additional time, compared with the straight way.

## A3 What was it? (about 1 hour)

<p align="center"><img src="../../docs/img/light/track_and_cascade.gif" width="760" alt="Animation: two invisible neutrinos hit the water; the first one makes a muon, whose light appears module by module along a long track, the second one a cascade, whose light appears around one place">
<br><em>Nobody sees the two neutrinos coming. At the stars they meet a nucleus of the water. The first one makes a muon and
leaves a long track. The second one makes only a cascade and leaves a ball of light. The color is the time.</em></p>

<p align="center"><img src="../../docs/img/light/more_energy.gif" width="760" alt="Animation: a cascade with more and more energy lights up more and more modules, and a plot with two logarithmic axes shows that the number of photons grows evenly with the energy">
<br><em>The same cascade with more and more energy. Ten times the energy gives ten times the light.</em></p>

**Goal:** tell a muon from a cascade, and measure the energy of a cascade.

**Data:** six riddles, and cascades whose energy you choose.

**From the package:** `generate`, `simulate`, `light_pulses`.

**At the meeting.** *Figure:* the light against the energy (A3.2). *Why:* why do two cascades with the same energy not
always leave the same amount of light?

**A3.1** *(easy)* Six events. Which of them are tracks, and which are cascades? Write down your answers before you
look at the truth. How do you tell them apart?

**A3.2** *(easy)* The same cascade with 10, 100, 1000 and 10 000 GeV. What happens to the light when the energy grows
by a factor of ten?

**A3.3** *(easy)* The energy of this cascade is hidden. Read it off the plot. How close did you get?

**A3.4** *(easy)* Now the hidden cascade is at another place. Is your answer still as good? Why is it different?

**Deliverables:** your six answers (A3.1); the light against the energy (A3.2); two hidden energies and your answers,
at the same place and at another one (A3.3, A3.4).

**Hints**
- A3.1: look at the shape and at the colors. How long does it take from the first light to the last?
- A3.2 and A3.3: both axes of the plot are logarithmic. From one thick line to the next the number grows by a factor
  of ten. The thin lines between 100 and 1000 are 200, 300, 400 and so on.
- A3.3: without the plot it works, too. Compare the light with that of the cascade with 1000 GeV.
- A3.4: find the star in the picture. Most of the light of this cascade flies to the upper right. Is there a string
  close by, or the edge of the telescope?

## A4 Where did it come from? (about 1 hour)

<p align="center"><img src="../../docs/img/light/two_lines.gif" width="760" alt="Animation: a muon crosses the telescope; every pulse adds a point to two plots, left-right against time and up-down against time; then a straight line goes through each plot, and their slopes make an arrow that lies close to the true track">
<br><em>The simple method. Every pulse becomes a point in two plots, and through each plot goes the best straight line. The
two slopes together make the arrow. At first it jumps around, but with more pulses it settles near the track.</em></p>

<p align="center"><img src="../../docs/img/light/up_or_down.gif" width="760" alt="Animation: the Earth with a telescope below its surface; muons from the air come only from above and end after a short way, neutrinos fly through the whole Earth; a dial collects the directions in the telescope">
<br><em>Muons from the air end after a few kilometers, so they come only from above. Neutrinos fly through the whole Earth. A
muon that comes from below must come from a neutrino. (Not to scale.)</em></p>

**Goal:** find the direction of a muon with two straight lines, and see how good this is.

**Data:** 2000 muons from neutrinos and 2000 muons from the air, on a quiet night: without noise. The notebook
simulates them in less than a minute.

**From the package:** `generate`, `linefit_events`, `angular_error`, `median_error`.

**At the meeting.** *Figure:* the two plots with their lines (A4.1). *Why:* why does a neutrino telescope look down,
through the whole Earth?

**A4.1** *(easy)* Two plots of one muon: left-right against time, and up-down against time. Does it fly to the left or
to the right, up or down? How do the lines tell?

**A4.2** *(easy)* The two slopes make an arrow. How far is it off for your muon, and how far is it typically off?

**A4.3** *(easy)* Look at the four worst answers. What do these muons have in common?

**A4.4** *(easy)* Muons from the air come only from above. How many of them seem to come from below? For one neutrino
up to a million muons arrive from the air. What does your number mean then?

**Deliverables:** the two plots of one muon and its direction (A4.1); the error of your muon and the typical one
(A4.2); the four worst answers (A4.3); the number of muons that seem to come from below (A4.4).

**Hints**
- A4.1: a line that goes up in the first plot means that x grows with time.
- A4.3: how close does the muon come to the middle of the telescope?
- A4.4: which part of the 2000 muons is it? Take the same part of a million.

## AB Bonus

**AB1** *(medium)* Build your own telescope with 96 modules. Choose the number of strings and the distances, but the
telescope should still see at least 75 of 100 muons. Who builds the one in which the simple method is best?

**AB2** *(easy)* A normal night: do A4.2 again, but with noise. What happens to the simple method? Do you have an idea
what one could do about it? In stage B a network finds its own way.

**Hints**
- AB1: `preset("full", noise_rate=0, event_type="track", n_strings=8, modules_per_string=12, string_spacing=50,
  module_spacing=20)` is the telescope of this stage. Change its numbers, simulate 2000 muons, and go on as in A4.2. A
  telescope sees a muon if it has at least five pulses.
- AB2: leave out `noise_rate=0`.
