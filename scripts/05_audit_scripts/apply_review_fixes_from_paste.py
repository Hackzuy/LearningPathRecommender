from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path


ARROW_RE = re.compile(r"\s*(?:→|->|=>|-->)\s*")


def parse_fix_line(line: str) -> tuple[int, str, str]:
    """
    Parse lines like:
      150 → r → Option Analysis
      151 -> x
      152 => a
      153 --> s

    Returns:
      (decision_row, choice, final_name_or_empty)
    """
    raw = line.strip()
    if not raw or raw.startswith("#"):
        raise ValueError("empty/comment")

    parts = ARROW_RE.split(raw)
    if len(parts) < 2:
        raise ValueError(f"Invalid line format: {line!r}")

    try:
        decision_row = int(parts[0].strip())
    except ValueError as exc:
        raise ValueError(f"Invalid decision row in line: {line!r}") from exc

    choice = parts[1].strip().lower()
    if choice not in {"a", "r", "x", "s"}:
        raise ValueError(f"Invalid decision choice {choice!r} in line: {line!r}. Use a/r/x/s.")

    final_name = ""
    if len(parts) >= 3:
        final_name = " → ".join(parts[2:]).strip()

    if choice == "r" and not final_name:
        raise ValueError(f"Rename line needs a final concept name: {line!r}")

    if choice in {"a", "x", "s"} and final_name:
        # Allow comments after the third arrow, but do not treat them as a final concept.
        # This keeps behavior strict enough to avoid accidental wrong renames.
        pass

    return decision_row, choice, final_name


def build_interactive_input(choice: str, final_name: str, reason: str) -> str:
    """
    manual_review_suspicious_mit_steps.py asks:
      choice
      if rename: new concept name
      reason/comment
    """
    if choice == "r":
        return f"r\n{final_name}\n{reason}\n"
    if choice == "x":
        return f"x\n{reason}\n"
    if choice == "a":
        return f"a\n{reason}\n"
    if choice == "s":
        return f"s\n{reason}\n"
    raise ValueError(choice)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Apply pasted review fixes by calling manual_review_suspicious_mit_steps.py redo-one for each decision row."
    )

    parser.add_argument(
        "--project-root",
        default=".",
        help="Project root. Default: current working directory.",
    )

    parser.add_argument(
        "--review-script",
        default=r"scripts\04_step_cleaning_scripts\manual_review_suspicious_mit_steps.py",
        help="Path to manual_review_suspicious_mit_steps.py relative to project root.",
    )

    parser.add_argument(
        "--reason",
        default="Manual correction after context audit.",
        help="Reason/comment passed into the redo prompt.",
    )

    parser.add_argument(
        "--no-search",
        action="store_true",
        help="Pass --no-search to the review script.",
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Parse and show actions without running the review script.",
    )

    parser.add_argument(
        "--stop-on-error",
        action="store_true",
        help="Stop at the first failed subprocess call.",
    )

    args = parser.parse_args()

    project_root = Path(args.project_root).resolve()
    review_script = Path(args.review_script)
    if not review_script.is_absolute():
        review_script = project_root / review_script

    if not review_script.exists():
        raise SystemExit(f"Review script not found: {review_script}")

    pasted = sys.stdin.read()

    if not pasted.strip():
        print("Paste fixes through stdin, for example:")
        print(r"""@'
150 → r → Option Analysis
151 → x
'@ | python scripts\05_audit_scripts\apply_review_fixes_from_paste.py --no-search""")
        raise SystemExit(1)

    fixes: list[tuple[int, str, str]] = []
    bad_lines: list[str] = []

    for lineno, line in enumerate(pasted.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        try:
            fixes.append(parse_fix_line(stripped))
        except ValueError as exc:
            bad_lines.append(f"line {lineno}: {exc}")

    if bad_lines:
        print("Invalid input lines:")
        for item in bad_lines:
            print("  " + item)
        raise SystemExit(1)

    if not fixes:
        raise SystemExit("No valid fixes found.")

    print(f"Project root: {project_root}")
    print(f"Review script: {review_script}")
    print(f"Fixes parsed: {len(fixes)}")

    for decision_row, choice, final_name in fixes:
        action = {"a": "accept", "r": "rename", "x": "reject", "s": "skip"}[choice]
        print(f"  decision_row={decision_row} action={action} final={final_name!r}")

    if args.dry_run:
        print("\nDry run only. Nothing changed.")
        return

    failures = 0

    for index, (decision_row, choice, final_name) in enumerate(fixes, start=1):
        cmd = [
            sys.executable,
            str(review_script),
            "--mode",
            "redo-one",
            "--decision-row",
            str(decision_row),
        ]

        if args.no_search:
            cmd.append("--no-search")

        interactive_input = build_interactive_input(choice, final_name, args.reason)

        print("\n" + "=" * 90)
        print(f"[{index}/{len(fixes)}] Applying decision_row={decision_row}")
        print("=" * 90)

        completed = subprocess.run(
            cmd,
            input=interactive_input,
            text=True,
            cwd=str(project_root),
        )

        if completed.returncode != 0:
            failures += 1
            print(f"[ERROR] decision_row={decision_row} failed with exit code {completed.returncode}")
            if args.stop_on_error:
                raise SystemExit(completed.returncode)

    print("\nDone.")
    print(f"Successful/attempted: {len(fixes) - failures}/{len(fixes)}")
    print(f"Failures: {failures}")
    print("The review script appends corrected decisions; it does not delete old audit rows.")


if __name__ == "__main__":
    main()
