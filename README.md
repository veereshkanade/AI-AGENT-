# Course Recommendation Agent

**My agent takes** a student profile (background, known skills, goal) **and produces** an ordered,
prerequisite-safe learning path with a reason for every course in it.

Built for the Rooman Technologies 24-Hour AI Agent Challenge — Category 1, Course Recommendation Agent.

---

## How it works (Approach)

This is a **hybrid agent**, not a single LLM call:

1. **Interpret** — Claude reads the student's free-text goal and maps it to specific skill IDs
   that exist in the course catalogue (`interpret_goal`). This is the only place the LLM makes a
   judgment call, and it's constrained to a fixed list of valid skill IDs.
2. **Compute** — Plain Python resolves the full prerequisite chain for those target skills and
   produces a topologically sorted course order (`resolve_prerequisites`). This step is
   deterministic — the LLM never sees or invents the ordering, so it cannot hallucinate a course
   sequence that violates a prerequisite.
3. **Explain** — Claude is given the *already-correct* order and the student's profile, and writes
   a short grounded reason for each step (`generate_rationale`). It's explicitly told not to
   reorder, add, or remove anything.

This split exists specifically so that correctness (the order) comes from code you can test and
trust, and only the natural-language explanation comes from the model.

---

## Setup

```bash
git clone <this-repo-url>
cd course-agent
pip install -r requirements.txt
export ANTHROPIC_API_KEY=your-key-here   # or copy .env.example to .env and export it
```

## Run

```bash
python agent.py
```

This runs all 4 sample student profiles in `data/profiles.json` against the catalogue in
`data/courses.json`, prints each result, and saves everything to `sample_outputs/all_paths.json`.

## Files

```
data/courses.json      # 15-course catalogue with prerequisite graph
data/profiles.json     # 4 sample student profiles
agent.py                # the agent
sample_outputs/          # saved run output (see below)
```

---

## Sample input/output

Example profile (`data/profiles.json`):
```json
{
  "name": "Ananya",
  "background": "Final-year CS student, comfortable with basic Python syntax from coursework.",
  "known_skills": ["python_basics"],
  "goal": "Become job-ready as a Python backend developer using Django."
}
```

Example output shape (from `sample_outputs/all_paths.json` after a real run):
```json
{
  "student": "Ananya",
  "target_skills": ["django_basics", "rest_api"],
  "path": [
    { "step": 1, "course_id": "py201", "course_name": "Intermediate Python & OOP", "level": "intermediate", "reason": "..." },
    { "step": 2, "course_id": "sql101", "course_name": "SQL Fundamentals", "level": "beginner", "reason": "..." },
    { "step": 3, "course_id": "django101", "course_name": "Django Fundamentals", "level": "intermediate", "reason": "..." },
    { "step": 4, "course_id": "drf201", "course_name": "Django REST Framework", "level": "advanced", "reason": "..." }
  ]
}
```

`sample_outputs/all_paths.json` in this repo contains the real output of a live run against all
4 profiles.

---

## Tradeoffs & what I'd improve with more time

- **Goal interpretation is a single LLM call with no validation loop.** If Claude returns a skill
  ID that doesn't exist in the catalogue, it's silently dropped rather than retried — with more
  time I'd add a retry-with-correction step.
- **One course per skill.** The catalogue currently assumes each skill is taught by exactly one
  course, which simplifies the graph but wouldn't scale to a catalogue with overlapping/elective
  courses. A real system would need to handle multiple courses satisfying the same skill and let
  the agent pick one (e.g., by level or student preference).
- **No persistence.** Each run is stateless; a real product would store student profiles and
  progress in a database rather than reloading from JSON each time.
- **No handling of ambiguous goals.** If a goal doesn't map cleanly to any catalogue skill, the
  agent just returns an empty path rather than asking a clarifying question — a more interactive
  version would loop back to the student.
- **Catalogue is hand-authored, not sourced from a real LMS.** In production this would pull from
  a live course database.
