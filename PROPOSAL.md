# Project proposal: when do concepts enter the J-space?

In our recent lecture on interpretability, Jack Lindsey discussed Anthropic's work on lenses,
particularly the J-lens and its extensions, such as the template lens and the oracle lens, which
enable researchers to gain insights into the model's internal, verbalizable thought processes
and can therefore be a crucial interpretability tool. However, he also noted that this technique
might not always apply, since not all responses seem to be routed through the J-space. The
original Anthropic J-lens paper hypothesizes that concepts appear there when they are
intermediate results that will be used for a later computation specified by the context, and that
they are bypassed when the computation is automatic, but this has not yet been tested. Our aim
is to determine when we can reliably use these lenses and when we cannot.

Therefore, scoping to the J-lens (the only one of these that is open-source), our research
proposal is to understand when a concept appears in the J-space. The original Anthropic J-lens
paper hypothesizes that concepts appear there when they are intermediate results that must be
passed to a later computation specified by the context (e.g. by an instruction), and that they are
bypassed when the computation is automatic.

To test this, we will build matched task pairs that share the same intermediate concept but differ
in how it is used: either automatically or through an instructed transformation (for example,
"take the country's capital and spell it backwards"). For around 8-10 task families, we will write down
our predictions in advance and then measure whether the intermediate appears in the J-lens
readout, and whether ablating the J-space directions hurts the model's performance on the task.
We will run this on open-weight models (e.g. Qwen3.5-9B), using Anthropic's open-source
J-lens code and pre-fitted lenses.

We also thought about an extension: can a model be trained to hide thoughts from the lens
outputs? We think this may happen either by training a model heavily on specific tasks, so that it
memorizes them and they become automatic computations, or by explicitly training the model to
hide things from the J-lens. Therefore, we will fine-tune the model on a task that initially goes
through the workspace and track whether its intermediates disappear from the J-lens readout as
the task becomes well-practiced. If they do, J-lens monitoring would be blind exactly on the
behaviors a model has been trained on most. We will also train a model that lies under pressure
against the J-lens and check two things: whether held-out monitors (such as a linear probe) still
catch the deception, and whether hiding it from the workspace costs the model capability on
tasks that need the workspace.

Theory of change: labs are starting to use the J-lens to audit models for deception and hidden
goals. However, a monitor that silently misses some computations gives false reassurance. By
mapping which computations enter the workspace and whether training can push them out, we
hope to show where J-lens monitoring can be trusted and where it is blind.
