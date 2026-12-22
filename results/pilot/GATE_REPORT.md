# Pilot gate: GO

Run: `pilot`

Rule (prereg): GO if excess disagreement >= 2 percentage points on any fine-grained benchmark for any provider pair, or any endpoint reads < 90% of easy canaries. Endpoints with >20% errors or provider mismatches, and pairs containing them, are ignored.

## Reasons

- large: DeepInfra vs Parasail: excess 0.090 on chartqa (n=100)
- large: DeepInfra vs Parasail: excess 0.060 on textvqa (n=100)
- mid: DeepInfra vs SiliconFlow: excess 0.065 on chartqa (n=100)
- mid: DeepInfra vs SiliconFlow: excess 0.020 on ocrbench (n=98)
- mid: DeepInfra vs SiliconFlow: excess 0.025 on textvqa (n=100)
- large@DeepInfra: easy-canary accuracy 0.37 < 0.9
- large@Parasail: easy-canary accuracy 0.33 < 0.9
- mid@DeepInfra: easy-canary accuracy 0.17 < 0.9
- mid@SiliconFlow: easy-canary accuracy 0.20 < 0.9
- small@Parasail: easy-canary accuracy 0.47 < 0.9

## Excess disagreement by pair (fine-grained pooled)

| pair | excess | 95% CI | one-sided p | n | TOST equivalent (±2 pts) | in H1–H3 |
|---|---|---|---|---|---|---|
| large: DeepInfra vs Parasail | +0.040 | [+0.021, +0.061] | 0.0001 | 400 | False | yes |
| mid: DeepInfra vs SiliconFlow | +0.029 | [+0.011, +0.049] | 0.0009 | 398 | False | yes |

## Endpoint health

| endpoint | n | errors | provider mismatch | usable |
|---|---|---|---|---|
| large@DeepInfra | 1100 | 0 | 0 | True |
| large@Parasail | 1100 | 0 | 0 | True |
| mid@DeepInfra | 1100 | 0 | 0 | True |
| mid@SiliconFlow | 1100 | 4 | 0 | True |
| small@Parasail | 1100 | 0 | 0 | True |

## Easy canaries

| endpoint | easy accuracy | n |
|---|---|---|
| large@DeepInfra | 0.37 | 30 |
| large@Parasail | 0.33 | 30 |
| mid@DeepInfra | 0.17 | 30 |
| mid@SiliconFlow | 0.20 | 30 |
| small@Parasail | 0.47 | 30 |
