"""Autoresearch loop: autonomous template optimization overnight.

Reads program.md for context, modifies templates.py using LLM,
evaluates, keeps improvements, reverts failures. Runs until stopped.

Usage:
    python scripts/autoresearch_loop.py
    python scripts/autoresearch_loop.py --max-iterations 20
"""

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

PROJECT_DIR = Path(__file__).parent.parent
TEMPLATES_PATH = PROJECT_DIR / "templates.py"
RESULTS_TSV = PROJECT_DIR / "experiments" / "results.tsv"
RESEARCH_NOTES = PROJECT_DIR / "experiments" / "research_notes.md"
PROGRAM_MD = PROJECT_DIR / "program.md"

LLM_BASE_URL = os.getenv("CSCS_BASE_URL", "https://api.swissai.svc.cscs.ch/v1/")
LLM_API_KEY = os.getenv("CSCS_API_KEY", "")
LLM_MODEL = os.getenv("CSCS_MODEL", "meta-llama/Llama-3.3-70B-Instruct")

# Track best score across iterations
best_score = 0.0
consecutive_discards = 0


def call_llm(system: str, user: str) -> str:
    """Call LLM for template generation ideas."""
    from openai import OpenAI

    client = OpenAI(base_url=LLM_BASE_URL, api_key=LLM_API_KEY)
    resp = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        temperature=0.7,  # Creative for generating new ideas
        max_tokens=4000,
    )
    return resp.choices[0].message.content or ""


def get_current_results() -> str:
    """Read results.tsv for context."""
    if RESULTS_TSV.exists():
        return RESULTS_TSV.read_text()
    return ""


def get_current_templates() -> str:
    """Read current templates.py."""
    return TEMPLATES_PATH.read_text()


def get_run_number() -> int:
    """Get next run number from results.tsv."""
    if not RESULTS_TSV.exists():
        return 1
    lines = RESULTS_TSV.read_text().strip().split("\n")
    if len(lines) <= 1:
        return 1
    last_line = lines[-1]
    try:
        return int(last_line.split("\t")[0]) + 1
    except (ValueError, IndexError):
        return len(lines)


def generate_new_templates(iteration: int) -> tuple[str, str]:
    """Ask LLM to suggest an improved templates.py.

    Returns (new_code, hypothesis_description).
    """
    system = """You are an ML engineer optimizing text templates for B2B embedding retrieval.
You modify a Python file (templates.py) that generates embedding text for companies.
The goal: maximize F1 score measuring how well embedding retrieval finds B2B suppliers.

RULES:
- Keep the exact function signatures: generate_supply_text(company, extraction) -> str and generate_demand_text(company, extraction) -> str
- Write GENERAL strategies, not company-specific hacks
- The embedding model is multilingual-e5-large (uses "passage: " prefix internally)
- Supply text = what the company produces. Demand text = what it needs to buy.
- The demand text is harder — it must INFER procurement needs from products/technologies
- Return ONLY the complete templates.py file content, nothing else
- Include the module docstring at the top"""

    results = get_current_results()
    current = get_current_templates()

    user = f"""Here are the experiment results so far:
```
{results}
```

Current templates.py (best so far):
```python
{current}
```

Based on the results pattern, suggest ONE specific change to improve the score.
Think about:
- Are products described specifically enough for embedding similarity?
- Does the demand text actually describe what a SUPPLIER would offer?
- Would restructuring the text help the embedding model find cross-sector matches?
- Is there too much noise (irrelevant fields) diluting the signal?

Return the COMPLETE new templates.py file with your change.
After the code, on a new line starting with "HYPOTHESIS:", explain what you changed and why in one sentence."""

    response = call_llm(system, user)

    # Parse code and hypothesis
    code = response
    hypothesis = "LLM-suggested optimization"

    if "HYPOTHESIS:" in response:
        parts = response.rsplit("HYPOTHESIS:", 1)
        code = parts[0].strip()
        hypothesis = parts[1].strip()

    # Clean markdown code fences if present
    if "```python" in code:
        code = code.split("```python", 1)[1]
        if "```" in code:
            code = code.rsplit("```", 1)[0]
    elif "```" in code:
        code = code.split("```", 1)[1]
        if "```" in code:
            code = code.rsplit("```", 1)[0]

    code = code.strip()

    # Validate that the code has both required functions
    if "def generate_supply_text(" not in code or "def generate_demand_text(" not in code:
        raise ValueError("Generated code missing required function signatures")

    return code, hypothesis


def run_evaluation() -> tuple[float, float, float]:
    """Run evaluate.py and extract metrics."""
    result = subprocess.run(
        [sys.executable, "-m", "b2b_text_gen.evaluate"],
        capture_output=True,
        text=True,
        cwd=str(PROJECT_DIR),
        timeout=300,
    )

    output = result.stdout + result.stderr

    # Parse METRIC line
    for line in output.split("\n"):
        if line.startswith("METRIC"):
            parts = line.split()
            score = precision = recall = 0.0
            for p in parts[1:]:
                key, val = p.split("=")
                if key == "score":
                    score = float(val)
                elif key == "precision":
                    precision = float(val)
                elif key == "recall":
                    recall = float(val)
            return score, precision, recall

    print(f"  WARNING: Could not parse METRIC from output")
    print(f"  stdout: {result.stdout[-500:]}")
    print(f"  stderr: {result.stderr[-500:]}")
    return 0.0, 0.0, 0.0


def git_commit(message: str) -> str:
    """Commit templates.py and return short hash."""
    subprocess.run(
        ["git", "add", "templates.py"],
        cwd=str(PROJECT_DIR),
        capture_output=True,
    )
    subprocess.run(
        ["git", "commit", "-m", message],
        cwd=str(PROJECT_DIR),
        capture_output=True,
    )
    result = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        cwd=str(PROJECT_DIR),
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def git_revert():
    """Revert templates.py to previous commit."""
    subprocess.run(
        ["git", "checkout", "--", "templates.py"],
        cwd=str(PROJECT_DIR),
        capture_output=True,
    )
    subprocess.run(
        ["git", "reset", "HEAD~1"],
        cwd=str(PROJECT_DIR),
        capture_output=True,
    )


def log_result(run_num: int, commit: str, score: float, precision: float,
               recall: float, status: str, description: str):
    """Append result to results.tsv."""
    line = f"{run_num:03d}\t{commit}\t{score:.4f}\t{precision:.4f}\t{recall:.4f}\t{status}\t{description}\n"
    with open(RESULTS_TSV, "a") as f:
        f.write(line)


def run_loop(max_iterations: int | None = None):
    """Main autoresearch loop."""
    global best_score, consecutive_discards

    # Read current best from results.tsv
    results_text = get_current_results()
    for line in results_text.strip().split("\n")[1:]:  # Skip header
        parts = line.split("\t")
        if len(parts) >= 4 and parts[5] == "keep":
            score = float(parts[2])
            if score > best_score:
                best_score = score

    print(f"{'=' * 60}")
    print(f"AUTORESEARCH LOOP — Starting")
    print(f"Best score so far: {best_score:.4f}")
    print(f"Max iterations: {max_iterations or 'unlimited'}")
    print(f"{'=' * 60}")

    iteration = 0
    while max_iterations is None or iteration < max_iterations:
        iteration += 1
        run_num = get_run_number()
        print(f"\n{'─' * 60}")
        print(f"Iteration {iteration} (run {run_num:03d}) — {datetime.now().strftime('%H:%M:%S')}")
        print(f"Best: {best_score:.4f} | Consecutive discards: {consecutive_discards}")

        # Step 1: Generate new templates
        try:
            print("  [1/4] Generating new template...")
            new_code, hypothesis = generate_new_templates(iteration)
            print(f"  Hypothesis: {hypothesis[:80]}")
        except Exception as e:
            print(f"  ERROR generating template: {e}")
            consecutive_discards += 1
            time.sleep(5)
            continue

        # Step 2: Write and commit
        backup = get_current_templates()
        TEMPLATES_PATH.write_text(new_code)
        commit_hash = git_commit(f"exp{run_num:03d}: {hypothesis[:72]}")
        print(f"  [2/4] Committed: {commit_hash}")

        # Step 3: Evaluate
        print("  [3/4] Evaluating...")
        try:
            score, precision, recall = run_evaluation()
            print(f"  Score: {score:.4f} (P={precision:.4f} R={recall:.4f})")
        except Exception as e:
            print(f"  ERROR during evaluation: {e}")
            TEMPLATES_PATH.write_text(backup)
            git_revert()
            log_result(run_num, commit_hash, 0, 0, 0, "error", f"eval error: {e}")
            consecutive_discards += 1
            continue

        # Step 4: Keep or revert
        if score > best_score:
            best_score = score
            consecutive_discards = 0
            status = "keep"
            print(f"  ✓ KEEP — New best: {best_score:.4f}")
        else:
            TEMPLATES_PATH.write_text(backup)
            git_revert()
            consecutive_discards += 1
            status = "discard"
            print(f"  ✗ DISCARD — {score:.4f} <= {best_score:.4f}")

        log_result(run_num, commit_hash, score, precision, recall, status, hypothesis[:100])

        # Brief pause between iterations
        time.sleep(2)

    print(f"\n{'=' * 60}")
    print(f"AUTORESEARCH COMPLETE")
    print(f"Best score: {best_score:.4f}")
    print(f"Total iterations: {iteration}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Autoresearch optimization loop")
    parser.add_argument(
        "--max-iterations", type=int, default=None,
        help="Max iterations (default: unlimited)",
    )
    args = parser.parse_args()
    run_loop(max_iterations=args.max_iterations)
