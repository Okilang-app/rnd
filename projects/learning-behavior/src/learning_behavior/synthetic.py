"""Seeded synthetic data generator. All outputs are marked synthetic and are for
pipeline verification only — never research evidence.

Generative story (known to the generator, latent to models):
  per learner x skill: BKT-like hidden known/unknown state with learn/guess/slip,
  exercise difficulty shifts correctness, hints raise it, retries after errors,
  delayed recall decays exponentially with a learner-skill half-life.
"""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta

import numpy as np

from .schemas import DelayedRecall, EventType, Exercise, ExerciseType, Interaction, Learner, Skill

SOURCE_VERSION = "synthetic-v1"
EPOCH = datetime(2026, 1, 5, 8, 0, tzinfo=UTC)
SKILLS = [s.value for s in Skill]
SUBSKILLS = {
    "vocabulary": ["food", "travel", "work"],
    "grammar": ["past_tense", "cases", "word_order"],
    "listening": ["gist", "detail"],
    "reading": ["gist", "inference"],
    "speaking": ["pronunciation", "fluency"],
}
ETYPE = {
    "vocabulary": ExerciseType.multiple_choice,
    "grammar": ExerciseType.fill_blank,
    "listening": ExerciseType.listening_choice,
    "reading": ExerciseType.multiple_choice,
    "speaking": ExerciseType.speaking_prompt,
}


def generate(
    n_learners: int = 120,
    events_per_learner: int = 100,
    n_exercises: int = 150,
    seed: int = 7,
    missing_rt_rate: float = 0.03,
):
    rng = np.random.default_rng(seed)
    exercises = []
    for i in range(n_exercises):
        sk = SKILLS[i % len(SKILLS)]
        sub = SUBSKILLS[sk][rng.integers(len(SUBSKILLS[sk]))]
        exercises.append(
            Exercise(
                exercise_id=f"ex{i:04d}",
                content_version="c1",
                target_language="en",
                skill_ids=[f"{sk}.{sub}"],
                exercise_type=ETYPE[sk],
                difficulty=round(float(rng.beta(2, 2)), 3),
                expected_answer=f"answer-{i}",
                prompt=f"[synthetic prompt {i} for {sk}.{sub}]",
            )
        )
    by_skill = {s: [e for e in exercises if e.primary_skill == s] for s in SKILLS}

    learners, interactions, recalls = [], [], []
    for li in range(n_learners):
        lid = f"L{li:05d}"
        learners.append(
            Learner(
                learner_id=lid,
                target_language="en",
                synthetic=True,
                self_reported_proficiency=["A1", "A2", "B1", "B2"][int(rng.integers(4))],
            )
        )
        ability = rng.normal(0, 1)
        p_init = {s: 1 / (1 + math.exp(-(ability + rng.normal(-0.5, 0.7)))) for s in SKILLS}
        known = {s: bool(rng.random() < p_init[s]) for s in SKILLS}
        learn = {s: float(np.clip(rng.normal(0.12, 0.05), 0.02, 0.4)) for s in SKILLS}
        half_life_h = {s: float(rng.lognormal(math.log(72), 0.6)) for s in SKILLS}
        last_practice: dict[str, datetime] = {}
        practice_count = dict.fromkeys(SKILLS, 0)

        t = EPOCH + timedelta(hours=float(rng.uniform(0, 72)))
        n_ev, sess = 0, 0
        while n_ev < events_per_learner:
            sess += 1
            sid = f"{lid}-s{sess:03d}"
            for _ in range(int(rng.integers(8, 20))):
                if n_ev >= events_per_learner:
                    break
                sk = SKILLS[int(rng.integers(len(SKILLS)))]
                ex = by_skill[sk][int(rng.integers(len(by_skill[sk])))]
                attempt = 1
                while True:
                    n_ev += 1
                    t += timedelta(seconds=float(rng.uniform(15, 90)))
                    eid = f"e{li:05d}{n_ev:05d}"
                    rt = int(rng.lognormal(math.log(8000 + 6000 * ex.difficulty), 0.5))
                    rt_val = None if rng.random() < missing_rt_rate else min(rt, 3_600_000)
                    if rng.random() < 0.03:
                        interactions.append(
                            Interaction(
                                event_id=eid,
                                learner_id=lid,
                                session_id=sid,
                                exercise_id=ex.exercise_id,
                                event_type=EventType.skip,
                                timestamp_utc=t,
                                attempt_index=attempt,
                                response_time_ms=rt_val,
                                hint_count=0,
                                correctness=None,
                                source_version=SOURCE_VERSION,
                            )
                        )
                        break
                    hints = int(rng.random() < (0.35 if not known[sk] else 0.08))
                    guess, slip = 0.2 + 0.1 * hints, 0.08
                    p = (1 - slip) if known[sk] else guess
                    p = float(np.clip(p - 0.25 * (ex.difficulty - 0.5), 0.02, 0.98))
                    correct = bool(rng.random() < p)
                    interactions.append(
                        Interaction(
                            event_id=eid,
                            learner_id=lid,
                            session_id=sid,
                            exercise_id=ex.exercise_id,
                            event_type=EventType.attempt,
                            timestamp_utc=t,
                            attempt_index=attempt,
                            response_time_ms=rt_val,
                            hint_count=hints,
                            correctness=correct,
                            response=None if correct else f"[synthetic wrong answer {n_ev}]",
                            source_version=SOURCE_VERSION,
                        )
                    )
                    practice_count[sk] += 1
                    last_practice[sk] = t
                    if not known[sk] and rng.random() < learn[sk]:
                        known[sk] = True
                    if correct or attempt >= 3 or n_ev >= events_per_learner:
                        break
                    attempt += 1
            t += timedelta(hours=float(rng.uniform(12, 96)))

        for sk, lp in sorted(last_practice.items()):
            interval = float(rng.uniform(6, 24 * 14))
            hl = half_life_h[sk] * (1 + 0.05 * practice_count[sk])
            p_recall = (0.92 if known[sk] else 0.3) * 2 ** (-interval / hl)
            recalls.append(
                DelayedRecall(
                    recall_id=f"r{li:05d}-{sk}",
                    learner_id=lid,
                    skill_id=sk,
                    assessment_time=lp + timedelta(hours=interval),
                    interval_since_practice_hours=round(interval, 3),
                    outcome=bool(rng.random() < p_recall),
                    source_version=SOURCE_VERSION,
                )
            )
    return learners, exercises, interactions, recalls


def invalid_examples() -> list[dict]:
    """Deliberately broken rows used to demonstrate quarantine."""
    base = {
        "learner_id": "L00000",
        "session_id": "L00000-s001",
        "exercise_id": "ex0000",
        "event_type": "attempt",
        "attempt_index": 1,
        "response_time_ms": 1000,
        "hint_count": 0,
        "correctness": True,
        "source_version": SOURCE_VERSION,
    }
    return [
        {**base, "event_id": "bad001", "timestamp_utc": "2026-01-05T10:00:00"},  # naive ts
        {
            **base,
            "event_id": "bad002",
            "timestamp_utc": "2026-01-05T10:00:00Z",
            "response_time_ms": -5,
        },
        {
            **base,
            "event_id": "bad003",
            "timestamp_utc": "2026-01-05T10:00:00Z",
            "exercise_id": "ex9999",
        },  # unknown exercise (FK)
        {
            **base,
            "event_id": "bad004",
            "timestamp_utc": "2026-01-05T10:00:00Z",
            "learner_id": "L99999",
        },  # unknown learner (FK)
        {
            **base,
            "event_id": "bad005",
            "timestamp_utc": "2026-01-05T10:00:00Z",
            "event_type": "skip",
        },  # skip with correctness
        {
            **base,
            "event_id": "e0000000001",
            "timestamp_utc": "2026-01-01T00:00:00Z",
            "correctness": False,
        },  # conflicting duplicate id
    ]
