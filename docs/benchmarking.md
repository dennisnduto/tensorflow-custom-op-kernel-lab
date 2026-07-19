# Benchmarking
Tracing occurs before warm-up. Timed samples follow warm-up; GPU samples call
`tf.experimental.async_wait`. JSON records median, mean, population deviation, p90/p95/p99,
environment metadata, shape, dtype, and numerical maximum errors. Results are configuration-local.
