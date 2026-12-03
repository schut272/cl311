"""Keep a ticket's policy-based estimate when later reports arrive.

Business days mean Monday-Friday; policy.txt provides no holiday calendar.
Only a complete policy line in an already checked reply can start an estimate.
This code calculates dates from report timestamps, without asking the LLM.
"""
import re
from datetime import datetime, timedelta

from .utils import load_text


def add_business_days(start, days):
    date = start
    while days > 0:
        date += timedelta(days=1)
        if date.weekday() < 5:
            days -= 1
    return date


def remaining_business_days(today, due):
    days = 0
    while today < due:
        today += timedelta(days=1)
        if today.weekday() < 5:
            days += 1
    return days


def merge_missing_details(ticket, details):
    for key in ("location", "when", "crew_needs"):
        if not ticket.get(key) and details.get(key):
            ticket[key] = details[key]


def with_completion_estimate(reply, ticket, received_at, already_reported=False):
    line = None
    match = None
    for policy_line in load_text("policy.txt").splitlines():
        candidate = re.fullmatch(
            r"(Reports about .+? go to .+?\.) The estimated completion time is (\d+) business days\.",
            policy_line.strip())
        if candidate and policy_line.strip() in reply:
            line = policy_line.strip()
            match = candidate
            break
    if line is None:
        return reply

    try:
        today = datetime.fromisoformat(received_at).date()
        estimate = ticket.get("completion_estimate")
        if estimate is None:
            reports = ticket.get("reports", [])
            first_time = reports[0]["time"] if reports else received_at
            start = datetime.fromisoformat(first_time).date()
            days = int(match.group(2))
            due = add_business_days(start, days)
            estimate = {"policy_line": line, "first_report_time": first_time,
                        "business_days": days, "date": due.isoformat()}
        else:
            due = datetime.fromisoformat(estimate["date"]).date()
    except (ValueError, TypeError, KeyError):
        return reply

    ticket["completion_estimate"] = estimate
    remaining = remaining_business_days(today, due)
    if today > due:
        replacement = (match.group(1) + " The original estimated completion date was "
                       + due.isoformat() + ". This ticket is still open.")
    else:
        replacement = (match.group(1) + f" The estimated completion time is {remaining} business days."
                       + " The estimated completion date is " + due.isoformat() + ".")
    reply = reply.replace(line, replacement, 1)
    if already_reported:
        reply = reply.replace("Your report was added to ticket ",
                              "Your report was added to existing ticket ", 1)
    return reply
