# GlucoLoop, explained

Read this before any interview. The goal: you can explain every part in your own words. If you can't, we simplify the part until you can.

## 30-second version (fill in the numbers as we build)

"GlucoLoop turns synthetic glucose-monitor data into guidance. Plain code calculates the standard CGM metrics and forecasts the next 30 minutes, and I measure the forecast against a simple baseline. A language model only explains those numbers and answers questions from cited health sources, and it says 'I don't know' when it can't cite. Safety rules like low-glucose escalation are ordinary code, not model output. I tested it with a golden set and an adversarial set and compared a frontier model with a small model on faithfulness, latency and cost."

## Glossary (know these cold)

| Term | Meaning | Where in code |
|---|---|---|
| CGM | Sensor under the skin reporting glucose about every 5 minutes | `simulator.py` (288 readings/day) |
| mg/dL | Unit of glucose concentration used in the US and India | everywhere |
| TIR | Time in range: share of readings 70-180 mg/dL. Target > 70% | `metrics.in_range` |
| TBR | Time below range: < 70 (target < 4%) and < 54 (target < 1%) | `metrics.tbr`, `very_low` |
| TAR | Time above range: > 180 (target < 25%) and > 250 (target < 5%) | `metrics.tar`, `very_high` |
| CV | Coefficient of variation = SD / mean x 100. Target <= 36% | `metrics.cv_pct` |
| GMI | Estimated A1C from CGM: 3.31 + 0.02392 x mean glucose | `metrics.gmi` |
| AGP | Ambulatory glucose profile: percentiles by time of day over many days | `metrics.agp_profile` |
| Data sufficiency | Consensus asks for 14 days with the sensor active at least 70% of the time | `pct_data_present` |

## Design decisions and how to defend them

1. **Why synthetic data?** Real patient data needs consent and approvals, and a student can't responsibly hold it. Synthetic data lets me test the whole pipeline, and I state clearly that results show the pipeline works, not that it works on real patients.
2. **Why does code, not the LLM, compute metrics?** LLMs are unreliable at arithmetic, and a wrong glucose number is a safety problem. Code gives the same answer every time, and tests prove it. The LLM only phrases it.
3. **Why do missing readings never count as "target met"?** If a sensor was off, the absence of lows isn't good news. `targets_report` marks NaN as not met, and a test checks it.
4. **Why is the simulator seeded?** The same seed gives the same data, so every number in the README can be reproduced.
5. **Why store only redacted chat text?** Personal details should be masked before anything touches the database, so a leak of the database can't expose them.

## What the simulator does and doesn't do

It adds a baseline, a morning rise, a bump after each meal, occasional night lows and smoothly drifting noise, then blanks out some sensor gaps. It does **not** model insulin, medication, exercise, stress, illness or sleep, and meals are independent. Say this plainly. Knowing a model's limits is what interviewers look for.

## Day 1 self-test (answer out loud)

1. What does TIR measure and why is the target above 70%? *(Share of time at 70-180; a consensus target for most adults with type 1 or 2.)*
2. Why are 54 and 70 treated as different thresholds? *(Below 70 is Level 1 low, below 54 is Level 2, which is clinically serious.)*
3. Two patients have the same mean glucose. How can one still be riskier? *(Higher CV: bigger swings and more lows and highs. Compare p03, CV about 36%, with p01, about 16%.)*
4. Which of your tests would catch someone changing the 180 boundary? *(`test_boundaries_follow_the_consensus_definitions`.)*
5. What does the AGP show that a mean doesn't? *(When in the day things go wrong, such as post-breakfast spikes or night lows.)*
6. What is one limitation of your synthetic data? *(No insulin or exercise, so it can't show how those change glucose.)*

## Sources checked

- NIDDK summary of the 2019 consensus targets: https://www.niddk.nih.gov/health-information/professionals/diabetes-discoveries-practice/clinical-targets-for-continuous-glucose-monitoring-data
- GMI formula, Bergenstal et al., Diabetes Care 2018: https://pmc.ncbi.nlm.nih.gov/articles/PMC6196826/
- CV <= 36%, AACE CGM glossary: https://pro.aace.com/cgm/toolkit/glossary
- The original consensus paper (Battelino et al., Diabetes Care 2019): https://pmc.ncbi.nlm.nih.gov/articles/PMC6973648. I couldn't open it while preparing this, so read its abstract and tables yourself before quoting it.
