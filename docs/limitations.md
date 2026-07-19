# Limitations
Only Linux CUDA float32 is implemented. Atomic gamma accumulation is not bitwise deterministic.
No higher-order registered gradient exists for the backward op. SavedModels require loading the
library before graph deserialization. Validation claims are limited to VALIDATION.md.
