# Study design: skill-aware scheduling vs fixed schedule (proposal — not run)

**Question.** Does skill-aware scheduling (`lb recommend`) improve retention vs a fixed
round-robin schedule?

**Design.** Individually randomized, parallel two-arm trial, stratified by target language and
baseline proficiency band; 1:1 allocation via a pre-generated sequence held outside the product team.

**Population & consent.** Adult learners (18+) who opt in with informed consent describing
data use, the experimental arm and withdrawal. Minors are excluded unless a separate
authorization with guardian consent and safeguards is approved.

**Endpoints.**
- Primary: delayed recall accuracy on a standardized item set 7 days after the last practice of
  each skill (pre-registered items; assessors blind to arm).
- Secondary: time-to-mastery (sessions until 3 consecutive correct first attempts per skill),
  30-day recall, engagement (sessions/week), drop-out.

**Sample size.** To detect +5 pp recall (70% → 75%) with α=0.05 two-sided, power 0.8:
≈1,250 learners/arm before clustering inflation (items within learners); finalize with ICC from
pilot data.

**Analysis.** Pre-registered mixed-effects logistic model (learner random intercept, item
random intercept), intention-to-treat; CIs and effect sizes reported, no p-hacking across
secondary endpoints (Holm correction).

**Stopping.** Fixed horizon (8 weeks). Safety/harm stop if drop-out in treatment arm exceeds
control by >10 pp at the interim look (week 4). No efficacy early stopping.

**Data handling.** Pseudonymous IDs, withdrawal propagation, no external model calls with
learner data, retention limit agreed with DPO.
