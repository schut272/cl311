"""After running main.py --chat data/test_spanish_followups.json with an empty
ticket store, run python3 tests/check_spanish_followups.py to check its saved results.
"""
import json
import re
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"


def main():
    cases = json.loads((DATA / "test_spanish_followups.json").read_text())
    tickets = json.loads((DATA / "tickets.json").read_text())
    assert len(tickets) == 3, "Expected three distinct reports"
    by_id = {ticket["id"]: ticket for ticket in tickets}
    for conversation in cases:
        for turn in conversation["turns"]:
            expected = turn["expect"]
            ticket = by_id[expected["ticket"]]
            assert ticket["status"] == "open" and not ticket.get("processing_issues"), ticket["id"]
            records = (ticket["reports"] if expected["intent"] == "new_report"
                       else ticket.get("follow_ups", []))
            matches = [r for r in records if r["message"] == turn["message"]
                       and r["sender"] == conversation["sender"] and r["time"] == turn["time"]]
            assert len(matches) == 1, turn["message"]
            record = matches[0]
            assert record.get("intent", "new_report") == expected["intent"], turn["message"]
            if expected["intent"] == "status":
                for fact in (ticket["id"], "Public Works", ticket["completion_estimate"]["date"]):
                    assert fact in record["reply"], record["reply"]
    for ticket_id, time_pattern, place in (
            ("T-0001", r"monday", "28 Pine St"), ("T-0002", r"monday", "20 Union Ave"),
            ("T-0003", r"9\s*p\.?\s*m", None)):
        ticket = by_id[ticket_id]
        assert re.search(time_pattern, ticket["when"] or "", re.I), ticket
        assert ticket["location"] == place, ticket
    print("10 turns matched their expected tickets and intents. All three time and location checks passed.")


if __name__ == "__main__":
    main()
