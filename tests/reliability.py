"""Phase 3 reliability test: runs the test conversations N times and reports the pass rate.

Usage (from the project folder):
    python3 tests/reliability.py --check            check the test file only (no LLM needed)
    python3 tests/reliability.py --runs 3           run every conversation 3 times
    python3 tests/reliability.py --runs 3 --file data/test_conversations.json

Each run starts from an empty data/tickets.json. Every turn is checked for:
    1. intent: the intent main.converse() returns is the expected one;
    2. ticket: the turn is about the expected ticket (for a new report, the ticket that saved it);
    3. reply:  the reply is not empty;
    4. privacy: the reply has no phone number of a test sender.
A turn passes only if all four checks pass. The goal is a pass rate above 95%.

Ticket numbers in the test file are labels: the first new report expected as "T-0003" fixes which real
ticket "T-0003" means in that run, so one wrong ticket early on does not fail every later turn.
data/tickets.json is backed up first and put back afterwards. Results go to data/reliability_results.json.
"""
import argparse
import contextlib
import io
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DATA = ROOT / "data"
TICKETS = DATA / "tickets.json"
RESULTS = DATA / "reliability_results.json"

INTENTS = {"new_report", "status", "add_detail", "private_request", "other", "help"}
TICKET_LABEL = re.compile(r"^T-\d{4}$")
TEST_PHONE = re.compile(r"\b\d{3}-555-\d{4}\b")
GOAL = 0.95


def load_tests(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def check_file(conversations):
    """Returns a list of problems in the test file. An empty list means the file is usable."""
    problems = []
    created = set()
    turns = 0
    if not isinstance(conversations, list) or not conversations:
        return ["The file must be a non-empty JSON list of conversations."], 0, 0
    for number, conversation in enumerate(conversations, start=1):
        where = f"Conversation {number}"
        if not isinstance(conversation.get("sender"), str) or not conversation.get("turns"):
            problems.append(f"{where}: needs a sender and a list of turns.")
            continue
        for index, turn in enumerate(conversation["turns"], start=1):
            turns += 1
            at = f"{where}, turn {index}"
            for key in ("time", "message"):
                if not isinstance(turn.get(key), str) or not turn[key].strip():
                    problems.append(f"{at}: {key} must be a non-empty string.")
            expect = turn.get("expect")
            if not isinstance(expect, dict):
                problems.append(f"{at}: needs expect: {{intent, ticket}}.")
                continue
            if expect.get("intent") not in INTENTS:
                problems.append(f"{at}: intent must be one of {sorted(INTENTS)}.")
            label = expect.get("ticket")
            if label is not None and not (isinstance(label, str) and TICKET_LABEL.match(label)):
                problems.append(f"{at}: ticket must be null or like T-0003.")
            elif label is not None and expect.get("intent") != "new_report" and label not in created:
                problems.append(f"{at}: {label} is used before any new_report turn creates it.")
            if expect.get("intent") == "new_report":
                # A new report with no label is taken as the next ticket number.
                created.add(label or f"T-{len(created) + 1:04d}")
    return problems, len(conversations), turns


def ticket_saving(tickets, sender, turn):
    """The ticket whose reports hold this exact message, or None."""
    for ticket in tickets:
        for report in ticket.get("reports", []):
            if (report.get("sender") == sender and report.get("time") == turn["time"]
                    and report.get("message") == turn["message"]):
                return ticket["id"]
    return None


def run_once(conversations, run_number):
    """Runs every conversation once from an empty ticket store. Returns one result per turn."""
    import main  # imported here so --check needs no LLM packages
    from llm.utils import load_data

    TICKETS.write_text("[]\n", encoding="utf-8")
    labels = {}
    results = []
    for conversation in conversations:
        history = []
        sender = conversation["sender"]
        for turn in conversation["turns"]:
            report = {"time": turn["time"], "sender": sender,
                      "location": turn.get("location"), "message": turn["message"]}
            expect = turn["expect"]
            log = io.StringIO()
            with contextlib.redirect_stderr(log):
                try:
                    reply, intent, ticket_id = main.converse(report, history)
                    error = None
                except Exception as problem:  # a crash fails the turn, it does not stop the test
                    reply, intent, ticket_id, error = "", "crash", None, type(problem).__name__
            if intent == "new_report":
                ticket_id = ticket_saving(load_data("tickets.json"), sender, turn)

            label = expect.get("ticket")
            if label is None and expect["intent"] == "new_report":
                label = f"T-{len(labels) + 1:04d}"  # an unlabelled new report is the next ticket
            if label is None:
                want_ticket = None
            elif expect["intent"] == "new_report" and label not in labels:
                labels[label] = ticket_id  # the first report fixes what this label means
                want_ticket = ticket_id
            else:
                want_ticket = labels.get(label, label)

            failed = []
            if intent != expect["intent"]:
                failed.append(f"intent {intent} (expected {expect['intent']})")
            if label is None and ticket_id is not None and expect["intent"] != "new_report":
                failed.append(f"ticket {ticket_id} (expected none)")
            if label is not None and (ticket_id is None or ticket_id != want_ticket):
                failed.append(f"ticket {ticket_id} (expected {want_ticket})")
            if not isinstance(reply, str) or not reply.strip():
                failed.append("empty reply")
            elif TEST_PHONE.search(reply):
                failed.append("reply shows a phone number")
            if error:
                failed.append(f"crash: {error}")

            results.append({"run": run_number, "about": conversation.get("about", sender),
                            "message": turn["message"], "expected": expect,
                            "intent": intent, "ticket": ticket_id, "reply": reply,
                            "passed": not failed, "failed": failed})
    return results


def main_cli():
    parser = argparse.ArgumentParser(description="Phase 3 reliability test")
    parser.add_argument("--file", default=str(DATA / "test_reliability.json"))
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--check", action="store_true", help="only check the test file")
    args = parser.parse_args()

    conversations = load_tests(args.file)
    problems, conversation_count, turn_count = check_file(conversations)
    if problems:
        print("The test file has problems:")
        for problem in problems:
            print("  - " + problem)
        return 1
    print(f"Test file OK: {conversation_count} conversations, {turn_count} turns.")
    if args.check:
        return 0

    backup = TICKETS.read_text(encoding="utf-8") if TICKETS.exists() else "[]\n"
    all_results = []
    try:
        for run in range(1, args.runs + 1):
            results = run_once(conversations, run)
            all_results += results
            passed = sum(r["passed"] for r in results)
            print(f"Run {run}: {passed}/{len(results)} turns passed")
            for r in results:
                if not r["passed"]:
                    print(f"  FAIL [{r['about'][:4]}] {r['message']}\n       " + "; ".join(r["failed"]))
    finally:
        TICKETS.write_text(backup, encoding="utf-8")

    passed = sum(r["passed"] for r in all_results)
    rate = passed / len(all_results)
    RESULTS.write_text(json.dumps(all_results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nTotal: {passed}/{len(all_results)} turns passed = {rate:.1%} "
          f"({'meets' if rate > GOAL else 'below'} the {GOAL:.0%} goal)")
    print(f"Details: {RESULTS.relative_to(ROOT)}")
    return 0 if rate > GOAL else 1


if __name__ == "__main__":
    sys.exit(main_cli())
