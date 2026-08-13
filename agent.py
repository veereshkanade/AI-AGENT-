"""
Course Recommendation Agent
----------------------------
Takes a student profile (background, known skills, goal) and produces
an ordered, prerequisite-safe learning path with a reason for every step.

Design (see README "Approach" section for full reasoning):
  1. An LLM call maps the student's free-text goal to target skill IDs
     from the catalogue (interpretation step).
  2. Deterministic Python code computes the actual course order using a
     topological sort over the prerequisite graph. The LLM never invents
     or reorders the path -- this avoids hallucinated prerequisites.
  3. A second LLM call generates a short, grounded rationale for each
     course, given the student's profile and the fixed order.
"""

import json
import os
import sys
from pathlib import Path

from groq import Groq

MODEL = "llama-3.3-70b-versatile"  # free model on Groq; check https://console.groq.com/docs/models for current options
DATA_DIR = Path(__file__).parent / "data"


def load_catalogue():
    with open(DATA_DIR / "courses.json") as f:
        return json.load(f)


def load_profiles():
    with open(DATA_DIR / "profiles.json") as f:
        return json.load(f)


def build_skill_index(catalogue):
    """Map skill_id -> course that teaches it (assumes 1 course per skill in this catalogue)."""
    index = {}
    for course in catalogue:
        for skill in course["skills_taught"]:
            index[skill] = course["id"]
    return index


def extract_json(text):
    """
    Groq's models sometimes wrap JSON in ```json fences, add stray text
    around it, or tack on extra trailing characters (e.g. a stray closing
    bracket). Strip fences, then use JSONDecoder.raw_decode to parse just
    the first valid JSON value and ignore anything after it.
    """
    text = text.strip()
    if text.startswith("```"):
        text = text.split("```")[1]
        if text.startswith("json"):
            text = text[4:]
        text = text.strip()

    start = next((i for i, c in enumerate(text) if c in "[{"), None)
    if start is None:
        raise ValueError(f"No JSON object/array found in model output: {text!r}")

    decoder = json.JSONDecoder()
    obj, _ = decoder.raw_decode(text, start)
    return obj


def build_course_index(catalogue):
    return {c["id"]: c for c in catalogue}


def interpret_goal(client, profile, catalogue):
    """LLM call #1: map free-text goal -> a list of target skill_ids from the catalogue."""
    all_skills = sorted({s for c in catalogue for s in c["skills_taught"]})
    system = (
        "You map a student's stated goal to the most relevant skill IDs from a fixed list. "
        "Only return skill IDs that exist in the provided list. "
        "Respond with ONLY a JSON array of skill_id strings, nothing else."
    )
    user = (
        f"Available skill IDs: {all_skills}\n\n"
        f"Student background: {profile['background']}\n"
        f"Student goal: {profile['goal']}\n\n"
        "Which skill IDs (1-4 of them) best represent what this student needs to reach their goal?"
    )
    resp = client.chat.completions.create(
        model=MODEL,
        max_tokens=200,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    )
    text = resp.choices[0].message.content.strip()
    try:
        skills = extract_json(text)
    except (json.JSONDecodeError, ValueError):
        raise ValueError(f"Could not parse target skills from model output: {text!r}")
    return [s for s in skills if s in all_skills]


def resolve_prerequisites(target_skills, skill_index, course_index, known_skills):
    """
    Walk backward from target skills through prerequisites, collecting every
    course the student still needs, then topologically sort them.
    """
    known_course_ids = {
        cid for cid, c in course_index.items() if all(s in known_skills for s in c["skills_taught"])
    }

    needed = set()

    def visit(course_id, trail):
        if course_id in needed or course_id in known_course_ids:
            return
        if course_id in trail:
            raise ValueError(f"Circular prerequisite detected at {course_id}")
        course = course_index[course_id]
        for prereq_id in course["prerequisites"]:
            visit(prereq_id, trail | {course_id})
        needed.add(course_id)

    for skill in target_skills:
        if skill not in skill_index:
            continue
        visit(skill_index[skill], set())

    # Topological sort (Kahn's algorithm) restricted to `needed`
    in_degree = {cid: 0 for cid in needed}
    for cid in needed:
        for prereq_id in course_index[cid]["prerequisites"]:
            if prereq_id in needed:
                in_degree[cid] += 1

    queue = [cid for cid in needed if in_degree[cid] == 0]
    ordered = []
    while queue:
        queue.sort()  # deterministic ordering when there's a tie
        cid = queue.pop(0)
        ordered.append(cid)
        for other in needed:
            if cid in course_index[other]["prerequisites"] and other in in_degree:
                in_degree[other] -= 1
                if in_degree[other] == 0:
                    queue.append(other)

    if len(ordered) != len(needed):
        raise ValueError("Prerequisite graph has a cycle or is otherwise unresolvable.")

    return ordered


def generate_rationale(client, profile, ordered_course_ids, course_index):
    """LLM call #2: explain, in the student's context, why each course is in the path and in this order."""
    path_desc = "\n".join(
        f"{i+1}. {course_index[cid]['name']} ({cid}) - {course_index[cid]['description']}"
        for i, cid in enumerate(ordered_course_ids)
    )
    system = (
        "You are a course advisor. You are given a FIXED, already-correct course order -- "
        "do not reorder, add, or remove courses. For each course, write one or two sentences "
        "explaining why it fits this specific student, referencing their background/goal. "
        "Respond with ONLY a JSON array of objects: "
        '[{"course_id": "...", "reason": "..."}, ...] in the same order given.'
    )
    user = (
        f"Student background: {profile['background']}\n"
        f"Student goal: {profile['goal']}\n\n"
        f"Fixed course order:\n{path_desc}"
    )
    resp = client.chat.completions.create(
        model=MODEL,
        max_tokens=800,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    )
    text = resp.choices[0].message.content.strip()
    try:
        return extract_json(text)
    except (json.JSONDecodeError, ValueError):
        raise ValueError(f"Could not parse rationale from model output: {text!r}")


def recommend_path(client, profile, catalogue, skill_index, course_index):
    target_skills = interpret_goal(client, profile, catalogue)
    ordered_ids = resolve_prerequisites(
        target_skills, skill_index, course_index, set(profile["known_skills"])
    )

    if not ordered_ids:
        return {
            "student": profile["name"],
            "target_skills": target_skills,
            "path": [],
            "note": "Student already has all skills needed for this goal, or goal did not map to any catalogue skill.",
        }

    rationale = generate_rationale(client, profile, ordered_ids, course_index)
    reason_by_id = {r["course_id"]: r["reason"] for r in rationale}

    path = [
        {
            "step": i + 1,
            "course_id": cid,
            "course_name": course_index[cid]["name"],
            "level": course_index[cid]["level"],
            "reason": reason_by_id.get(cid, "(no reason returned)"),
        }
        for i, cid in enumerate(ordered_ids)
    ]

    return {"student": profile["name"], "target_skills": target_skills, "path": path}


def main():
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        print("ERROR: set the GROQ_API_KEY environment variable first.", file=sys.stderr)
        sys.exit(1)

    client = Groq(api_key=api_key)
    catalogue = load_catalogue()
    profiles = load_profiles()
    skill_index = build_skill_index(catalogue)
    course_index = build_course_index(catalogue)

    results = []
    for profile in profiles:
        print(f"Generating path for {profile['name']}...")
        result = recommend_path(client, profile, catalogue, skill_index, course_index)
        results.append(result)
        print(json.dumps(result, indent=2))
        print("-" * 60)

    out_path = Path(__file__).parent / "sample_outputs" / "all_paths.json"
    out_path.parent.mkdir(exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved all results to {out_path}")


if __name__ == "__main__":
    main()
