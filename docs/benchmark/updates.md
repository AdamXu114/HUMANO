# Maintaining benchmark results

The leaderboard separates two training protocols, each with ID and OOD evaluation:

| Protocol | Training scope | Policy scope |
| --- | --- | --- |
| Per-Suite | Individual suite | One policy per suite |
| Joint | All suites | One policy shared across suites |

The initial published numbers belong to Per-Suite. Joint results are unpublished; do not copy Per-Suite scores into Joint or represent missing results as zero.

## Recording an update

For every new or revised result, record the date, submitting team/institution, model, protocol, split, and a public source (paper, repository, or evaluation report). Identify the submitting institution rather than inferring it from the model's original developer. Revisions should explain which earlier result changed.

Include the checkpoint, evaluation configuration, seeds, repeat count, successful/total episodes, per-suite ID scores or per-condition OOD scores, and the averaging rule in the linked report. Keep reported averages as published; do not silently recompute them using a different weighting rule.

Update both the website benchmark data and the README's matching protocol/split section, then append the entry to Benchmark Updates. Leave unavailable results explicitly unpublished. The website homepage and benchmark page share their update feed.

Website results, submissions and update records are maintained in `website/public/benchmark-data.js`. Both homepage and benchmark page read this file. See [website maintenance guide](../../website/BENCHMARK-MAINTENANCE.md) for the four result arrays, metadata and update snapshots. Run `node website/scripts/validate-data.cjs` before building.

## Review

Build the website with `npm run build` from `website/`. Check all four protocol/split combinations, source links, the update feed, and the layout on desktop and mobile before publication.
