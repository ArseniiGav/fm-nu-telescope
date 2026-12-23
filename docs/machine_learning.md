# What is machine learning?

This page explains the basics with pictures: what it means that a computer learns, what happens in a training, and which
numbers you choose yourself. The tasks are in section B0 of
[tasks/stageB_networks/](../tasks/stageB_networks/README.md#b0-what-is-machine-learning-about-1-hour). Every picture
shows simulated muons of the toy telescope and real trainings. The page [How a network reads light](networks.md) goes on
from here.

## A rule from examples

<p align="center"><img src="img/machine_learning/learning_from_examples.gif" width="760" alt="Animation: a muon crosses the telescope, and every module of one string adds a point to a plot, its height and the time of its first light; then the curve of a network moves into the points and answers for a module that is broken"></p>

**Who writes the rule?** Usually a person writes the rule, and the computer follows it. LineFit, the simple method of
stage A, is such a rule. In **machine learning** nobody writes the rule. The computer gets **examples**, and it finds a
rule that fits them.

An example is a question with its right answer. The question is called the **input**, the right answer the **label**. In
the picture the input is the height of a module, and the label is the time at which this module saw the first light of
the muon. The network learns from eleven modules. Then it answers for the twelfth one, which is broken. This is the
whole point: a good rule also works for questions that were not among the examples. The field calls this
**generalization**.

Learning from questions with right answers is called **supervised learning**. If the answer is a number, as here, the
task is a **regression**. If the answer is a kind of thing, for example "muon" or "noise", it is a **classification**.

## Training: turning the knobs

<p align="center"><img src="img/machine_learning/downhill.gif" width="760" alt="Animation: on the left a straight line turns until it lies on the points, on the right a glowing dot walks step by step to the deepest place of a sea floor, the map of the loss"></p>

**A model has knobs.** A **model** is a function that turns an input into an answer. The simplest one is a straight
line. It has two knobs, the slope and the offset. The knobs of a model are called **parameters** or **weights**.

**The loss tells how wrong the model is.** Here it is the mean of the squared distances between its answers and the
labels.

**Training walks downhill.** Every place on the map stands for one line, and the deeper the water, the smaller the loss
of this line. The computer does not see the map. It only feels which way is downhill at its place, and it takes a small
step. Then it feels again. This is called **gradient descent**. In PyTorch one step looks like this:

```python
loss = ((model(x) - y) ** 2).mean()  # how wrong are the answers?
optimizer.zero_grad()
loss.backward()  # which way is downhill, for every knob?
optimizer.step()  # one step downhill
```

The largest networks are trained with the same loop. They only have more knobs and more examples.

## The learning rate

<p align="center"><img src="img/machine_learning/learning_rate.gif" width="760" alt="Animation: the same walk on the map with three learning rates; the first one hardly moves, the second one reaches the deepest place, the third one jumps over it back and forth, and its loss grows"></p>

**How large is a step?** This is the **learning rate**. If it is too small, the training takes forever. If it is too
large, the steps jump over the deepest place, back and forth, and the loss can even grow. A good one lies in between.

## From a line to a network

<p align="center"><img src="img/machine_learning/neurons.gif" width="760" alt="Animation: a network with one, two and six neurons learns the same points, which form a V; every neuron adds a line with one bend, and the sum of two such lines is already a V"></p>

**A neuron makes a line with one bend.** A muon that crosses the string makes a V: the modules near the crossing see the
light first. No straight line can follow it. A **neural network** can. It consists of **neurons**. Each of them
multiplies the input by a weight, adds a second weight and sets everything below zero to zero. This last step is the
**activation function**, here `ReLU`. The result is a line with one bend. The network adds up the lines of all its
neurons and an offset. With two neurons this is already a V. The more neurons, the more flexible is the curve.

In larger networks the neurons stand in several **layers**: the answers of one layer are the inputs of the next one.
This is why it is called **deep learning**.

## Learned by heart

<p align="center"><img src="img/machine_learning/learned_by_heart.gif" width="760" alt="Animation: the curve of a network first follows the light of the muon, also at the hidden modules; then the training goes on, and it bends down to two noise points; the training loss falls to zero, the validation loss rises again"></p>

**More training is not always better.** In this night two of the examples are noise. After 43 steps the curve is close
to the light of the muon and ignores the two noise points. After 4000 steps it runs through every single example, also
through the noise. The **training loss** is almost zero, but the network has become worse. It has learned its examples
by heart. This is called **overfitting**.

**How do we notice?** Four modules are hidden from the network. The training does not use them, so they show how good
the network is on something new. They are the **validation examples**. The **validation loss** falls at first and then
rises again. The best moment to stop is its lowest point.

Three things help against overfitting: more examples, a smaller network, or an earlier stop. The opposite also happens:
a model that is too stiff for its examples, like a straight line for the V. This is called **underfitting**.

## Hyperparameters

<p align="center"><img src="img/machine_learning/hyperparameters.gif" width="760" alt="Animation: nine networks learn the same points side by side, with three learning rates and three numbers of neurons; the network with the smallest validation loss gets a frame"></p>

**The numbers that you choose.** The training finds the weights. But before it starts, somebody has to choose the number
of neurons, the learning rate and the number of steps. Such numbers are called **hyperparameters**. Nobody can calculate
the best ones. One tries several and takes those with the smallest validation loss.

| | parameters (weights) | hyperparameters |
|---|---|---|
| who chooses them? | the training | you, before the training |
| how? | step by step downhill on the training loss | try several, compare the validation loss |
| examples | slope and offset of the line, the weights of all neurons | learning rate, number of neurons and layers, number of steps |
| how many? | 2 for the line, 159 000 for the network of section B2 | a handful |

After many tries the validation loss is a little too good: we have picked the numbers that suit these examples best. So
the final result needs a third group, the **test examples**, which nobody has used before.

## The same recipe for larger questions

<p align="center"><img src="img/machine_learning/light_front.gif" width="760" alt="Animation: colored lines in the water move into place while a network learns when the light comes to every place; then the front that it has found moves through the telescope together with the muon"></p>

**Two inputs.** Now the network gets the position of a module in the water, two numbers, and learns when the light comes
there. It has seen 78 modules. Between them it can answer for every place, and there its answers form the light front of
the muon. Nobody has told it about Cherenkov light. Far from all examples it can only guess (the faint lines).

**The whole event.** In section B2 the input is the full list of pulses, the label is the direction of the muon, and the
examples are 10 000 muons. With so many examples, every step uses only 64 of them, a **batch**. One pass over all
examples is an **epoch**. Everything else stays the same: ask, measure the loss, take a step downhill.

## Read more

- [A Neural Network Playground](https://playground.tensorflow.org/): build a small network in the browser, change its
  hyperparameters and watch it learn.
- 3Blue1Brown, [Gradient descent, how neural networks learn](https://www.3blue1brown.com/lessons/gradient-descent/): a
  video and a text.
- S. J. D. Prince, [Understanding Deep Learning](https://udlbook.github.io/udlbook/), MIT Press, free as a PDF. Chapters
  2 and 3 start like this page: a line with two parameters, the map of its loss, and neurons that add a bend.
