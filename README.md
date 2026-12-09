# TOKEN RADAR v5

[![make.fun · token-radar-01](https://make.fun/badge/token-radar-01.svg)](https://make.fun/bounty/token-radar-01?utm_source=github&utm_medium=readme&utm_campaign=token-radar-01)
[![rank](https://make.fun/badge/token-radar-01/micayuna/token-radar-01-v5/rank.svg)](https://make.fun/bounty/token-radar-01/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=token-radar-01)
[![reward](https://make.fun/badge/token-radar-01/micayuna/token-radar-01-v5/reward.svg)](https://make.fun/bounty/token-radar-01?utm_source=github&utm_medium=readme&utm_campaign=token-radar-01)

[Token Radar bounty](https://make.fun/bounty/token-radar-01) · [Leaderboard](https://make.fun/api/competitions/token-radar-01/leaderboard) · [Submissions](https://make.fun/api/submissions/)

A token launch radar: it reads a sealed DefiLlama snapshot (758 protocols, snapshot 2026-11-14, floor $50,000,000, watchlist 40), ranks the 198 pre-token protocols by implied launch value, and gives each one a concrete 7-step farm plan with costs and times. Every number is computed from the snapshot itself — no protocol name is hardcoded, and the model shows its own homework on the dashboard.

## What changed in v5

v4 sharpened the odds model but pointed it the wrong way: its top-10 was dominated by old, shrinking protocols (one at 7D −19.6% with an unknown age scored 84.3% odds). v5 fixes the conditioning flaw at the root:

- **Odds conditioning fix.** The odds target is P(records a token). In the cross-section, old protocols usually *already* record a token — but a protocol that has run for years and still records no token is evidence it may *never* launch. The two probabilities point opposite ways, so `ageLog` and `missAge` are **not candidates** for the odds model at all: no reward for being old-and-still-tokenless, no blind bonus for a missing `listed_at`. Age still shapes launch value through the size curve and value ladder, where its sign is validated held-out.
- **Direction gate on growth.** Every growth term uses only the positive part, `max(0, growth)`, and is kept only with a non-negative coefficient. A shrinking protocol never scores higher odds than the same protocol growing.
- **Repeated selection.** Odds and ladder selection now use a mean+t rule over the 10 repeated-CV folds: a term is kept only when its mean delta beats a materiality threshold (Brier > 0.002, RMSE > 0.02) and t = mean/(sd/√10) > 1.5, plus the direction gate. The old both-folds-in-≥3/5 count had no power — per-fold Brier noise (~0.011) exceeds the typical real delta (0.003–0.009), so a real +0.0087 improvement won both folds in only 2 of 5 repeats. Platt calibration is fitted out-of-fold, and a peer-rate blend is kept only when it improves Brier on both halves of a nested split. The dashboard reports AUC/Brier for the odds the board actually uses (blend if kept, otherwise the Platt-calibrated logistic), full-fit and held-out — never the empty-logistic metrics.
- **Category factor as a prior.** Launch value is defined as curve × category multiple, with the factor entering at coefficient 1.0 — a structural prior, not a fitted term. The fitted category effect does not generalise held-out (train-only delta −0.153 to −0.212; leave-one-out −0.012, neutral; the full-data +0.243 is leakage from singleton categories), so the ladder only tests deviations from the prior (a fitted scaling, contribution (coef−1.0) × log(catFactor), with the factor computed train-only in CV).
- **Honest bands.** The P25–P75 band comes from one 200-resample bootstrap spread only, widened by a single scalar `z` calibrated to 50% nominal held-out coverage — a P25–P75 band is a 50% interval by definition, so the old 50–70% target was over-coverage that inflated the ratio. Residual sigma, bootstrap and odds uncertainty are no longer stacked multiplicatively.
- **Full ledger.** 758 = 198 ranked + 416 live-token (144 with a market cap, 85 fitted the curve) + 144 set aside with a reason each.
- **Cover.** The subtitle is back ("computed from the snapshot itself, no name is hardcoded, and the model shows its own homework"), and card #1 shows walk-forward miss vs flat, not just R². The model tables show kept odds terms with their standardised coefficients and signs.

## Method

1. **Size curve.** Huber log-log fit of `ln(mcap)` on `ln(TVL)` over the comps: protocols that record a token, pass the visible-legs rule (not CEX / bridge / wrapped / staked / versioned) and are not CDP, with a market-cap/TVL ratio in [0.005, 50] and the raw (unwinsorised) log market cap. An augmented curve (age, positive growth, chain count) is kept only when repeated 2-fold ×5 CV says it wins. Walk-forward: dated comps only, ordered by `listed_at` — the earlier half trains, the later half tests (50/50).
2. **Value ladder.** Launch value is defined as curve × category multiple (coefficient 1.0, a structural prior — see above). Greedy forward selection on the residuals from that base tests deviations from the prior (a fitted scaling of `log(catFactor)`, contribution `(coef−1.0) × log(catFactor)`, with the factor computed train-only in CV) plus add-on terms, under the mean+t kept rule (mean RMSE delta > 0.02 and t > 1.5 over 10 folds) plus the direction gate above. A slug-length placebo is run as a negative control and is never kept.
3. **Token odds.** Logistic P(records a token) over all 758 protocols, features from the snapshot only (category peer rate, log TVL, positive growth, TVL rank in category, chain count, growth × log TVL), Platt-calibrated out-of-fold, selected by the mean+t rule (mean Brier delta > 0.002 and t > 1.5 over 10 folds) plus the direction gate. The dashboard reports AUC/Brier for the odds actually used by the board (blend if kept, otherwise the Platt-calibrated logistic), full-fit and held-out.
4. **Implied value = launch value × odds.** Launch value is the curve × category factor (+ kept ladder terms) evaluated at the protocol's current TVL; odds scale it to an expected value.
5. **Rank ranges and bands.** 200 bootstrap resamples of the comps, refitting curve + ladder each time: P10–P90 rank ranges, P25–P75 value bands whose half-width is `z` times a spread that combines the bootstrap fit spread and the curve's residual sigma in quadrature (not stacked multiplicatively), with `z` calibrated to 50% nominal held-out coverage.
6. **Farm economics.** Bridge $3 + 0.3% swap on the capital + gas at the mid-point of the protocol's cheapest chain. Claim is pro-rata, `implied × 7.5e-7`. Worth means net > $0 and ≥ $3/hour; Marginal means net > $0 but slower; Skip means the claim does not cover the cost.

## Board shape

198 rows: 40 watchlist + 138 below-floor (pre-token, by TVL) + 20 off-list (above the floor, records no token, passes all visible legs, not on the watchlist, top 20 by TVL). Never CEX / bridge / wrapped / staked / versioned. Ranks 1–198, implied value non-increasing. Deterministic: one seeded RNG, sorted tie-breaks, two runs byte-identical.

## Validation

Numbers below are from the final run. "TBD" means the value is only known after the run — the coordinator fills it in; nothing here is invented.

- Size curve: `ln(mcap) = 6.686 + 0.5398 · ln(TVL)`, R² = 0.212, RMSE = 1.7031 ln, n = 85 comps; walk-forward RMSE = 1.6594 vs flat 1.8855 (n = 32).
- Value ladder: 0 terms kept of 8 tried — base is the curve + 1.0×log(category factor) prior (category factor as a structural prior, coefficient 1.0); the fitted scaling (total category coefficient 2.243) was rejected — mean RMSE delta −0.1233, t −4.21. Placebo (slug length): rejected.
- Token odds: AUC held-out = 0.6637, Brier held-out = 0.2251 (base 0.2476, Platt 0.2235, a = 0.0542, b = 0.6692). Kept odds terms: catTokenRate (standardised coefficient 1.0603), chainLog (0.445).
- Peer-rate blend: kept (weight 0.53).
- Range honesty: coverage 0.4884, median band ratio 11.23×, z = 0.70, median rank width 9.
- Farm: 11 Worth / 45 Marginal / 142 Skip, median cost $5.15.
- Total implied: $1,096,368,784. Ledger: 758 = 198 + 416 + 144. Checksum: board FNV-1a over slug:implied (as shown on the dashboard) = 2114993d; sha256(board.json) = 33ad89774c52dc708c5d8066d9091f619b05a69ba5bdde761839a8afff6eab4f.

## Run

Node 22, standard library only, no network:

```
mkdir -p out && MAKEFUN_OUTPUT_DIR=out node main.ts --input <snapshot.json|directory>
```

`main.ts` writes `board.json`, `data.js`, copies `dashboard/` and `screenshots/` to the output directory, and writes `dossier.json` with `buildDossier` from `vendor/makefun-board.ts` (the kit's library, byte for byte).

## Files

- `main.ts` — entrypoint: read snapshot, build the board, write outputs + dossier.
- `lib/model.ts` — the whole model: curve, ladder, odds, bootstrap, farm plans, ledger.
- `vendor/makefun-board.ts` — make.fun's dossier library, copied from the kit unchanged.
- `dashboard/` — the static page (`index.html`, `app.css`, `app.js`; under 64 KB total, no network).
- `screenshots/` — the board, a detail view and a filtered view (rendered by the coordinator).

## License

MIT — see `LICENSE`.
