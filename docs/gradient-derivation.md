# Gradient derivation
For `y=x*r*gamma`, `r=(sum(x²)/H+epsilon)^-1/2`, the product and chain rules give
`dx=r*gamma*dy-x*r³*sum(dy*gamma*x)/H`. Summing `dy*x*r` over rows gives `dgamma`.
Mask multiplication makes both contributions zero for masked rows.
