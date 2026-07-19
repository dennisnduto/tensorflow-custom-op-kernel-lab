# Design decisions
The raw op exposes inv_rms to avoid recomputation. The public API hides it by default. A compiled
gradient provides predictable native execution. Direct raw-op gradient registration is opt-in to
keep TensorFlow internal imports out of the public path.
