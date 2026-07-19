# Operation contract
`FusedMaskedRmsNorm(x[B,S,H], mask[B,S], gamma[H], epsilon>0)` returns `y[B,S,H]` and
`inv_rms[B,S]`. `H` must be positive. CPU T is float/double; GPU T is float.
