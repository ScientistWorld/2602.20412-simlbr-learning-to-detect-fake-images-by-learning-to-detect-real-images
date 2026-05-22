# Research Direction

Future work in this gym should stay within robust AI-generated image detection
under generator shift.

Allowed directions include detector training objectives, representation choices,
calibration, class-balance control, and robustness strategies that preserve the
single-source training protocol. A future method may change the model family as
long as it is evaluated on the same artifact contract and does not use held-out
generator labels for training.

Out of scope: dataset-specific shortcuts, training on all test generators for
the single-source protocol, hardcoding generator identity, or optimizing for
paper-reported values instead of measured method outputs.
