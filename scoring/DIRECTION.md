# Research Direction

Future work in this gym should stay within robust AI-generated image detection under generator shift.

Allowed directions include improving latent-space regularization, feature-space boundary learning, generator-agnostic calibration, and training schedules for the frozen-embedding detector. A future method may change the detector as long as it is evaluated on the same real/fake artifacts and does not use the held-out generator labels for training.

Out of scope: switching to a dataset-specific shortcut, training on all test generators for the single-source protocol, hardcoding generator identity, or scoring with paper-reported numbers instead of method outputs.
