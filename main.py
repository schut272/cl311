"""CityLink 311: joins the tools into one assistant.

Interactive: python3 main.py
Batch:       python3 main.py path/to/reports.json
Chat:        python3 main.py --chat                       (type as a resident, follow-ups included)
Chat file:   python3 main.py --chat data/test_conversations.json
Tickets are saved in data/tickets.json. Batch mode does not reset tickets.
Exit status 1 indicates reports needing review or reports that could not be saved.
"""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

from llm.conversation import WELCOME, handle_followup, remember
from llm.details import extract_details
from llm.duplicates import find_duplicate
from llm.fact_check import check_reply
from llm.language import translate_inbound, translate_reply
from llm.privacy import keep_private, redact
from llm.private_data import asks_for_private_data, decline_reply
from llm.reply import fixed_reply, write_reply
from llm.sorter import sort_report
from llm.ticket_dates import merge_missing_details, with_completion_estimate
from llm.utils import load_data, save_data
from llm.unusual import handle_unusual

# Sorter results handled by the unusual-message tool.
UNUSUAL_TEAMS = (None, "customer_service")


def find_ticket(tickets, ticket_id):
    for ticket in tickets:
        if ticket["id"] == ticket_id:
            return ticket
    return None


# Goals 1 and 3: initialize a ticket, including for a single report.
def new_ticket(tickets, text, language, sorted_report, details):
    return {
        "id": "T-" + str(len(tickets) + 1).zfill(4),
        "status": "open",
        # Redacted English text for the downstream tools.
        "text": text,
        "language": language,
        "team": sorted_report["team"],
        "urgency": sorted_report["urgency"],
        # Problem location, not the sender's phone location.
        "location": details["location"],
        "when": details["when"],
        "crew_needs": details["crew_needs"],
        # append_report() records the first report and updates the count.
        "report_count": 0,
        "related_reports": [],
        "reports": [],
    }


# Exclude original reports and error records from downstream tools.
def tool_ticket(ticket):
    return {key: value for key, value in ticket.items()
            if key not in ("reports", "processing_issues")}


# Store the original report and final reply in the README format.
def append_report(ticket, report, reply):
    ticket["reports"].append({
        "time": report["time"],
        "sender": report["sender"],
        "location": report["location"],
        "message": report["message"],
        "reply": reply,
    })
    ticket["report_count"] = len(ticket["reports"])


# Goal 1: retry unsupported replies, then use the reply tool's fallback.
def checked_reply(ticket, already_reported):
    ticket = tool_ticket(ticket)
    reply = write_reply(ticket, already_reported)
    result = check_reply(reply, ticket)
    if not result["supported"]:
        unsupported = []
        for claim in result["claims"]:
            if claim["source"] is None:
                unsupported.append(claim["claim"])
        reply = write_reply(ticket, already_reported, unsupported)
        result = check_reply(reply, ticket)
        if not result["supported"]:
            return fixed_reply(ticket)
    return reply


# Translation confirmation is retained for manual testing only.
def resident_confirms(inbound):
    if inbound["back_translation"] is not None:
        print('Is this your message? "' + inbound["back_translation"] + '" (y/n)')
        return input("> ").strip().lower() in ("y", "yes")
    return True


# Goal 3: request missing crew details without guessing from phone metadata.
def missing_information(details):
    requests = []
    if not details["location"]:
        requests.append("Please provide the problem location, such as a street address, intersection, or landmark.")
    if not details["when"]:
        requests.append("If known, please tell us when you first noticed the problem.")
    if not details["crew_needs"]:
        requests.append("Please describe the problem or work that is needed.")
    return " ".join(requests)


def handle_unusual_report(text):
    return handle_unusual(text)["reply"]


# Log the exception type only to avoid exposing private information.
def record_issue(ticket, stage, error):
    ticket.setdefault("processing_issues", []).append({
        "report_number": len(ticket["reports"]) + 1,
        "stage": stage,
        "error_type": type(error).__name__,
    })


# Acknowledge a saved report without inventing a team or estimate.
def recovery_reply(ticket):
    return ("Thank you for your message. It has been saved under ticket "
            + ticket["id"] + ". I could not complete automated processing of your message.")


# Coordinate the tools and return (reply, complete).
def handle_report(inbound, report, inbound_error=None):
    tickets = load_data("tickets.json")

    # Keep partial results for recovery if a tool fails.
    text = None
    language = None
    sorted_report = {"team": None, "urgency": None}
    details = {"location": None, "when": None, "crew_needs": None}
    ticket = None
    duplicate_of = None
    stage = "translate_inbound"
    complete = True
    english_reply = None
    # Goal 6: the sender's own details, which must never appear in a reply.
    private_items = [report["sender"]] if report.get("sender") else []

    try:
        if inbound_error is not None:
            raise inbound_error
        language = inbound["language"]

        stage = "privacy"
        redacted = redact(inbound["english"])
        text = redacted["redacted_text"]
        private_items.extend(redacted["items"])

        # Goal 5: a request for another person's details gets a polite "no" and is not sent to a team.
        stage = "private_data"
        private_request = asks_for_private_data(text)
        if not private_request:
            stage = "sorter"
            sorted_report = sort_report(text)
        if private_request:
            ticket = new_ticket(tickets, text, language, sorted_report, details)
            ticket["team"] = None
            ticket["kind"] = "private_data"
            tickets.append(ticket)
            english_reply = decline_reply()
        elif sorted_report["team"] in UNUSUAL_TEAMS:
            ticket = new_ticket(tickets, text, language, sorted_report, details)
            ticket["team"] = None
            tickets.append(ticket)
            stage = "unusual"
            english_reply = handle_unusual_report(text)
        else:
            stage = "details"
            details = extract_details(text)

            stage = "duplicates"
            # Skip matching when there are no open city tickets.
            # Otherwise duplicates.py determines whether the report matches.
            candidates = [tool_ticket(t) for t in tickets
                          if t.get("status") == "open" and t.get("team") not in UNUSUAL_TEAMS]
            if candidates:
                duplicate = find_duplicate(text, sorted_report["team"], details["location"], candidates)
                duplicate_of = duplicate["duplicate_of"]

            if duplicate_of is not None:
                if not any(t["id"] == duplicate_of for t in candidates):
                    raise ValueError("Duplicate tool returned an ineligible ticket ID.")
                ticket = find_ticket(tickets, duplicate_of)
                ticket["related_reports"].append(text)
                merge_missing_details(ticket, details)
            else:
                # Goal 3: an unmatched report gets its own ticket.
                ticket = new_ticket(tickets, text, language, sorted_report, details)
                tickets.append(ticket)

            stage = "reply"
            english_reply = checked_reply(ticket, duplicate_of is not None)
            # Keep the reply tool's fallback, but flag the missing estimate.
            if english_reply == fixed_reply(tool_ticket(ticket)):
                complete = False
                record_issue(ticket, stage, ValueError("Policy estimate unavailable."))
            english_reply = with_completion_estimate(
                english_reply, ticket, report["time"], duplicate_of is not None)
            if duplicate_of is None:
                extra = missing_information(details)
                if extra:
                    english_reply += " " + extra
            # Courtesy and information requests are not policy claims.
            english_reply += " Thank you for your report."

        stage = "translate_reply"
        # Use the current resident's language, even for a duplicate.
        reply = translate_reply(english_reply, language)["translated_reply"]
        if not isinstance(reply, str) or not reply.strip():
            raise ValueError("Empty translated reply.")

    except Exception as error:
        complete = False
        # Preserve failed reports without guessing a duplicate match.
        if ticket is None:
            ticket = new_ticket(tickets, text, language, sorted_report, details)
            ticket["status"] = "needs_review"
            tickets.append(ticket)

        # Reuse an already selected ticket if only its reply failed.
        record_issue(ticket, stage, error)
        if stage == "translate_reply" and english_reply is not None:
            # Keep the English reply if outbound translation fails.
            reply = english_reply
        else:
            reply = recovery_reply(ticket)
            if stage in ("duplicates", "reply") and ticket["team"] not in UNUSUAL_TEAMS and duplicate_of is None:
                extra = missing_information(details)
                if extra:
                    reply += " " + extra
            if language:
                try:
                    translated = translate_reply(reply, language)["translated_reply"]
                    if not isinstance(translated, str) or not translated.strip():
                        raise ValueError("Empty recovery translation.")
                    reply = translated
                except Exception as translation_error:
                    record_issue(ticket, "recovery_translation", translation_error)

    # Goal 6: last check, so no name, phone number or email address leaves in a reply.
    try:
        reply = keep_private(reply, private_items)
    except Exception as error:
        complete = False
        record_issue(ticket, "keep_private", error)

    # Save before acknowledging receipt; disk errors must reach the caller.
    append_report(ticket, report, reply)
    save_data("tickets.json", tickets)
    return reply, complete


# Shared entry point; batch mode skips translation confirmation.
def run(report, confirm=True):
    try:
        inbound = translate_inbound(report["message"])
    except Exception as error:
        reply, complete = handle_report(None, report, inbound_error=error)
    else:
        if confirm and not resident_confirms(inbound):
            print("Please type your message again.")
            return None
        reply, complete = handle_report(inbound, report)
    print(reply)
    return complete


# Validate the full JSON list before processing any reports.
def load_batch(filename):
    with open(filename, encoding="utf-8") as file:
        reports = json.load(file)
    if not isinstance(reports, list):
        raise ValueError("Input must be a JSON list of reports.")
    for number, report in enumerate(reports, start=1):
        if not isinstance(report, dict) or not {"time", "sender", "location", "message"} <= report.keys():
            raise ValueError(f"Report {number}: missing required fields.")
        for key in ("time", "sender", "message"):
            if not isinstance(report[key], str) or not report[key].strip():
                raise ValueError(f"Report {number}: {key} must be a nonempty string.")
        # Phone location may be null; otherwise validate its coordinates and radius.
        location = report["location"]
        if location is not None:
            if not isinstance(location, dict) or not all(
                type(location.get(key)) in (int, float)
                for key in ("latitude", "longitude", "accuracy_m")
            ):
                raise ValueError(f"Report {number}: invalid phone location.")
            if not (-90 <= location["latitude"] <= 90 and -180 <= location["longitude"] <= 180
                    and 0 <= location["accuracy_m"] < float("inf")):
                raise ValueError(f"Report {number}: phone location out of range.")
    return reports


# Reject older ticket formats rather than overwrite stored reports.
def check_ticket_store():
    tickets = load_data("tickets.json")
    if not isinstance(tickets, list) or any(
        not isinstance(t, dict) or not isinstance(t.get("reports"), list)
        or t.get("report_count") != len(t["reports"]) for t in tickets
    ):
        raise ValueError("Ticket store uses an older or invalid format. Back it up and reset it to [] before testing.")


# Process in file order and distinguish recovered reports from completed ones.
def run_batch(filename):
    reports = load_batch(filename)
    completed = 0
    review = 0
    unsaved = 0
    for number, report in enumerate(reports, start=1):
        print(f"Processing report {number}/{len(reports)}", file=sys.stderr)
        try:
            if run(report, confirm=False):
                completed += 1
            else:
                review += 1
                print(f"Report {number} saved; needs review.", file=sys.stderr)
        except Exception as error:
            unsaved += 1
            print(f"Report {number} could not be confirmed saved: {type(error).__name__}", file=sys.stderr)
    print(f"Saved: {completed + review}/{len(reports)}; complete: {completed}; "
          f"needs review: {review}; not confirmed saved: {unsaved}", file=sys.stderr)
    # A recovered report still indicates an incomplete integration run.
    return 1 if review or unsaved else 0


# Manual reports use the same structure but have no phone metadata.
def interactive_report(message):
    return {"time": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "sender": None, "location": None, "message": message}


def run_interactive(message):
    try:
        if run(interactive_report(message)) is False:
            print("Report saved; needs review.", file=sys.stderr)
    except (OSError, NotImplementedError, ValueError, ConnectionError) as error:
        print(f"Could not process report: {type(error).__name__}", file=sys.stderr)


# Phase 3: one turn of a two-way conversation.
# Follow-ups (status, added details, refusals) are answered by llm/conversation.py;
# a new report goes through the Phase 2 path above, unchanged.
def converse(report, history):
    try:
        result = handle_followup(report, history)
    except Exception as error:
        # Never ignore a message: save it for staff review, as in Phase 2.
        print(f"  (follow-up step failed: {type(error).__name__})", file=sys.stderr)
        reply, _ = handle_report(None, report, inbound_error=error)
        return reply, "needs_review", None
    if result["reply"] is not None:
        return result["reply"], result["intent"], result["ticket_id"]
    reply, _ = handle_report(result["inbound"], report)
    remember(history, reply)
    return reply, "new_report", None


def show_turn(sender, message, reply, intent, ticket_id):
    print(f"\n[{sender}] Resident: {message}")
    print(f"CityLink: {reply}")
    print(f"  ({intent}" + (f" -> {ticket_id}" if ticket_id else "") + ")", file=sys.stderr)


# A conversation file is a JSON list of {"sender": ..., "turns": [{"time", "location", "message"}, ...]}.
def load_conversations(filename):
    with open(filename, encoding="utf-8") as file:
        conversations = json.load(file)
    if not isinstance(conversations, list):
        raise ValueError("Input must be a JSON list of conversations.")
    for number, conversation in enumerate(conversations, start=1):
        if not isinstance(conversation, dict) or not isinstance(conversation.get("sender"), str) \
                or not isinstance(conversation.get("turns"), list) or not conversation["turns"]:
            raise ValueError(f"Conversation {number}: needs a sender and a list of turns.")
        for turn in conversation["turns"]:
            if not isinstance(turn, dict) or not all(isinstance(turn.get(k), str) and turn[k].strip()
                                                     for k in ("time", "message")):
                raise ValueError(f"Conversation {number}: each turn needs a time and a message.")
    return conversations


def run_conversations(filename):
    conversations = load_conversations(filename)
    for conversation in conversations:
        history = []
        sender = conversation["sender"]
        for turn in conversation["turns"]:
            report = {"time": turn["time"], "sender": sender,
                      "location": turn.get("location"), "message": turn["message"]}
            reply, intent, ticket_id = converse(report, history)
            show_turn(sender, turn["message"], reply, intent, ticket_id)
    return 0


def run_chat(debug=False):
    print("Welcome to CityLink 311, the Tacoma FIRST 311 text line.")
    print("CityLink: " + WELCOME)
    print("\nWhich phone number are you texting from? This links your messages to your tickets.")
    sender = input("(Press Enter to use the demo number 253-555-0100) > ").strip() or "253-555-0100"
    history = []
    while True:
        message = input("\nResident> ").strip()
        if message.lower().strip(" .!") in ("quit", "exit", "bye", "goodbye", "stop"):
            print("CityLink: Thank you for contacting Tacoma FIRST 311. Goodbye!")
            return 0
        if not message:
            continue
        report = {"time": datetime.now().strftime("%Y-%m-%d %H:%M"), "sender": sender,
                  "location": None, "message": message}
        reply, intent, ticket_id = converse(report, history)
        print(f"CityLink: {reply}")
        if debug:
            print(f"  ({intent}" + (f" -> {ticket_id}" if ticket_id else "") + ")", file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description="CityLink 311")
    parser.add_argument("input_file", nargs="?", type=Path, help="JSON list of incoming reports")
    parser.add_argument("--chat", action="store_true",
                        help="two-way conversations: follow-ups, status checks and added details")
    parser.add_argument("--debug", action="store_true", help="in chat, show what the assistant decided")
    args = parser.parse_args()
    try:
        check_ticket_store()
        if args.chat:
            if args.input_file is not None:
                return run_conversations(args.input_file)
            return run_chat(args.debug)
        if args.input_file is not None:
            return run_batch(args.input_file)
    except (OSError, ValueError) as error:
        print(f"Unable to start: {error}", file=sys.stderr)
        return 1

    print("CityLink 311. Type a report, demo, or quit.")
    while True:
        message = input("\n> ").strip()
        if message.lower() in ("quit", "exit"):
            return 0
        if not message:
            continue
        # Retain the original demo, which uses a different input format.
        if message.lower() == "demo":
            for case in load_data("cases.json")["cases"]:
                run_interactive(case["report"])
        else:
            run_interactive(message)


if __name__ == "__main__":
    sys.exit(main())
