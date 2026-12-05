"""CL311 Unusual messages: replies to messages that are not city problems.

Function: handle_unusual(message)

Input:
    message (str): the resident's message in English (already translated).
    Sample: "What's the weather like in Tacoma this weekend?"

Output (dict):
    reply (str): relevant lines copied from data/policy.txt, or a safe fixed reply
                 when the policy does not cover the message.
    answered (bool): True if a policy line answers the message,
                     False if the safe default reply was used.
    Sample: {"reply": "Sorry, I can't provide weather forecasts. Please check a trusted weather service for current information.",
             "answered": False}

The LLM never writes the reply. It only picks line numbers of the policy,
and code copies those lines, so no fact can come from the LLM's memory.
The ticket for an unusual message has team = None (made by the main program).
Test it: python3 llm/unusual.py
"""
import re

import ollama

# This lets the file work both as "python3 llm/unusual.py" and as "from llm.unusual import ...".
if __package__:
    from .utils import load_text, read_json
else:
    from utils import load_text, read_json


instruction = """You are an assistant for Tacoma FIRST 311.
A resident sent a message that is not a normal report of a city problem.
Below is the city policy, one numbered line at a time.
Pick the policy lines that directly answer or help with the message."""

context = """Rules:
1. Only pick lines that really answer the message. Do not guess.
2. If the message describes an emergency (fire, injury, crime happening
   now, danger to a person), pick the line about calling 911.
3. If the message asks about the 311 phone number, hours, address,
   or how to report, pick the matching lines.
4. If no line helps (weather, jokes, wrong number, topics the city
   policy does not cover), pick no lines.
5. Pick at most 3 lines."""

examples = """Example 1:
Policy:
1. For an emergency, call 911.
2. The help desk is open Monday to Friday.
3. Reports about potholes go to Public Works.
Message: Someone is hurt on my street, please hurry!
Output: {"lines": [1]}

Example 2:
Policy:
1. For an emergency, call 911.
2. The help desk is open Monday to Friday.
3. Reports about potholes go to Public Works.
Message: Is your help desk open on Tuesdays?
Output: {"lines": [2]}

Example 3:
Policy:
1. For an emergency, call 911.
2. The help desk is open Monday to Friday.
3. Reports about potholes go to Public Works.
Message: What is the best pizza place in town?
Output: {"lines": []}"""

output_format = """Return exactly one JSON object with one key: "lines".
The value is a list of line numbers (integers), or an empty list [].
Do not include explanations, additional keys, or Markdown."""

WEATHER_QUERY = re.compile(r"\b(weather|forecast|temperature)\b", re.IGNORECASE)
WEATHER_REPLY = (
    "Sorry, I can't provide weather forecasts. "
    "Please check a trusted weather service for current information."
)


def policy_lines(policy):
    """The policy as a list of lines, without blank lines and the title line."""
    lines = []
    for line in policy.splitlines():
        line = line.strip()
        if line and "policy (summary" not in line.lower():
            lines.append(line)
    return lines


def build_prompt(message, lines):
    numbered = ""
    for number, line in enumerate(lines, start=1):
        numbered += f"{number}. {line}\n"
    prompt = f"""<instruction>{instruction}</instruction>
<context>{context}</context>
<examples>{examples}</examples>
<output_format>{output_format}</output_format>
<query>Policy:
{numbered}
Message: {message}
Output:</query>"""
    return prompt


def default_reply(lines):
    """Safe reply: the 911 line and the phone lines of the policy, copied as they are."""
    wanted = ("for an emergency", "inside tacoma city limits")
    chosen = []
    for line in lines:
        if line.lower().startswith(wanted):
            chosen.append(line)
    return " ".join(chosen)


def pick_lines(message, lines):
    """Asks the LLM for line numbers. Returns a list of valid, unique numbers.
    Returns None if 3 tries all gave an unusable answer."""
    prompt = build_prompt(message, lines)

    for attempt in range(3):
        output = ollama.generate(
            model="llama3.2",
            prompt=prompt,
            format="json",
            options={"num_predict": 200}
        )

        try:
            answer = read_json(output.response)
            numbers = answer.get("lines")
        except Exception:
            continue

        if isinstance(numbers, list):
            valid = []
            for number in numbers:
                if isinstance(number, int) and 1 <= number <= len(lines):
                    if number not in valid:
                        valid.append(number)
            if len(valid) == len(numbers):
                return valid[:3]

    return None


def handle_unusual(message):
    # Weather is outside the city policy. Answer directly so the model cannot
    # mistakenly return unrelated emergency or 311 contact information.
    if WEATHER_QUERY.search(message):
        return {"reply": WEATHER_REPLY, "answered": False}

    lines = policy_lines(load_text("policy.txt"))
    numbers = pick_lines(message, lines)

    if numbers:
        reply = " ".join(lines[number - 1] for number in sorted(numbers))
        return {"reply": reply, "answered": True}

    return {"reply": default_reply(lines), "answered": False}


if __name__ == "__main__":
    while True:
        message = input("Message (or 'quit'): ")
        if message.strip().lower() == "quit":
            break
        print(handle_unusual(message))
