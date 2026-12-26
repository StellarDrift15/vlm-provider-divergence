# Follow-up tests: summary so far

Plan: `prereg/prereg_followup.md`, frozen at tag `vlm-prereg-followup` on 2026-12-25 before any of these
calls. Tests K, B and L are complete. J (matched uncertainty) and M (AI judges) are still to come.

**Excess** is the share of items where two providers' answers differ, minus how often each provider's
own answers change on a repeat. All values are in percentage points with 95% CIs.

| test | question | result |
|---|---|---|
| **K** | How does switching provider compare with rewording the prompt? | about as many changed answers for 4 of 6 pairs, more for 2, fewer for none |
| **B** | Do DeepInfra's fp8 and fp4-listed Gemma endpoints differ? | not supported; negligible within ±2 points |
| **L** | Does the MMStar effect survive a 512-token limit? | supported for the 235B pair, inconclusive for the 30B pair; supported for all 10 Gemma pairs |

## K. Provider switch and rewording

Estimate only, no hypothesis. DeepInfra endpoint, 2,400 fine-grained items, two rewordings of the
instruction line.

| pair | provider excess | rewording excess | provider minus rewording | switching provider changes |
|---|---|---|---|---|
| large: DeepInfra vs Parasail | +4.2 | +3.4 [+2.6, +4.1] | +0.9 [-0.1, +1.9] | about as many |
| mid: DeepInfra vs SiliconFlow | +3.5 | +3.5 [+2.8, +4.3] | -0.0 [-1.0, +1.0] | about as many |
| gemma: DeepInfra vs Featherless | +7.3 | +5.6 [+4.7, +6.4] | +1.7 [+0.7, +2.8] | more |
| gemma: DeepInfra vs Parasail | +4.9 | +5.6 [+4.7, +6.4] | -0.7 [-1.7, +0.3] | about as many |
| gemma: DeepInfra vs PrimeIntellect | +4.9 | +5.6 [+4.7, +6.4] | -0.6 [-1.6, +0.4] | about as many |
| gemma: DeepInfra vs SiliconFlow | +7.7 | +5.6 [+4.7, +6.4] | +2.1 [+0.9, +3.3] | more |

- The two rewordings differ: 3.4 and 3.3 for large, 3.8 and 3.2 for mid, 6.7 and 4.5 for gemma. Two
  rewordings do not represent all harmless ones.
- The provider replies are from 2026-12-23 and the rewording replies from 2026-12-25 and 26.

## B. One company, two listed precisions

- **Excess:** +0.0 [-0.3, +0.3], one-sided p = 0.47. B-H1 is not supported. The equivalence test calls the
  difference negligible within ±2 points.
- **Accuracy:** no difference (90% CI ±0.1 points).
- **For scale:** the ten cross-company Gemma pairs have an excess of 4.6 to 8.0 points.
- **Billing check:** 6% of the replies pinned to `deepinfra/turbo` were charged at an fp8 price and may have
  come from another endpoint. Without the 263 items affected, the excess is +0.1 [-0.3, +0.4]. The replies
  pinned to `deepinfra/fp8` were charged at the prices of its `priority` and `flex` versions, also listed
  as fp8.

**Exploratory, not in the plan** (`scripts/b_raw_text.py`): raw reply text differs on 9.0% of items between
two fp8 runs, 8.8% between two turbo runs and 9.2% between fp8 and turbo in the same session. Between
DeepInfra fp8 and Parasail it differs on 24.3%.

**Reading.** The two endpoints differ no more than each differs from itself. They may serve the same copy of the
model, or the listed precisions may make no visible difference here. These data cannot tell which. They do not
show that precision has no effect in general, or that a listing is wrong.

## L. MMStar without the 32-token limit

Items count only if all four replies have a readable answer letter. A pair that loses more than 10% of its
items is called inconclusive.

| pair | excess | items lost | unread replies compared as text | 32-token result | L-H1 |
|---|---|---|---|---|---|
| large: DeepInfra vs Parasail | +3.2 [+1.3, +5.1] | 2.8% | +4.0 [+2.1, +6.1] | +7.4 | **supported** (Holm p 0.0006) |
| mid: DeepInfra vs SiliconFlow | +4.9 [+2.8, +7.3] | 11.0% | +6.0 [+3.8, +8.2] | +7.4 | **inconclusive** |
| gemma, 10 pairs | +3.1 to +8.0, all CIs above 0 | 6.6% to 7.6% | +3.1 to +7.6 | +10.1 to +17.9 | supported in all 10 (replication) |

- **The effect survives, but it is smaller.** The 32-token MMStar values should not be used as headline
  numbers. L also reads letters with stricter rules, so the change from the 32-token result mixes the longer
  limit and the new reader.
- **The 30B pair missed the 10% limit by 5 items** (55 of 500 lost, 50 allowed). Its estimate is above 0 both ways,
  but the plan's rule applies and the paper must call it inconclusive.
- Most unread replies were still cut off at 512 tokens.

## Data notes

- All 42,600 calls succeeded after one retry of 39 rate-limited calls. No reply came from another company.
- S2 started 9.0 hours after S1 instead of 2.5 to 4 hours (see Deviations). L2 started 3.4 hours after L1.
- Spend: S1 $2.01, S2 $0.77, L1 $0.50, L2 $0.50.
