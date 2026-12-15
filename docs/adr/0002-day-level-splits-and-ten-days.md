# ADR-0002: Day-level splits; 8 days first, then holdout + 10-day 5/2/3

Date: 2026-12-15
Status: Accepted

## Context
CSE-CIC-IDS2018 has 10 days. The submitted phase used 8 (train 14/15/16/21
Feb, validation 22/23 Feb, test 28 Feb + 2 Mar), excluding 20 Feb (DDoS) and
1 Mar (infiltration). Random window splits would leak the same attack episode
across train and test.

## Decision
Splits are always by whole day, chronological, no day in two partitions,
preprocessing fitted on train only. The two unused days are used in order:
(1) evaluate the shipped 8-day checkpoint on 20 Feb + 1 Mar untouched, with
its own validation thresholds and no tuning — a clean generalisation holdout;
(2) retrain on all 10 days with a chronological 5/2/3 split: train
14/15/16/20/21 Feb, validation 22/23 Feb (unchanged), test 28 Feb + 1/2 Mar.

## Alternatives considered
- Throw both days straight into training: loses the only untouched
  generalisation evidence we will ever have for the 8-day model.
- Original plan split (train 14+15, val 16, test 21+22): superseded; the
  current split covers more attack families per partition.
- Excluding 20 Feb because of its flow volume: unnecessary at state level —
  a day yields ~1,000-1,400 thirty-second states regardless of flow count.

## Consequences
After the retrain, old 8-day metrics are historical; canonical numbers become
the 10-day ones and must be labelled as such everywhere (README, reports,
resume, LinkedIn). Legacy experiment scripts keep their hardcoded 8-day lists
as historical record; only the canonical pipeline/trainer move to 10 days.
