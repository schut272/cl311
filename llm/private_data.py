"""Goal 5: finds requests for another person's private details and politely says no.

Functions:
    asks_for_private_data(message) -> bool
    decline_reply() -> str

Input:
    message (str): the message in English, with the sender's own details already hidden by Privacy.
    Sample: "Why did the police come to my house? Give me the phone number of the person who reported this."

Output:
    asks_for_private_data: True if the message asks for someone else's name, phone number, email,
                           address, message, or who made a report.
    decline_reply: a polite "no". It names no person and no detail from data/tickets.json.
                   After the "no", it only copies lines from data/policy.txt, so it adds no new facts.
    Sample: "Sorry, we cannot share another resident's name, phone number, email address or message,
             including who made a report. Tacoma FIRST 311 is the best way to ask for a city service
             and follow its progress. Inside Tacoma city limits, call 3-1-1. ..."

Clear key words are found by code, so an obvious request is never missed.
The LLM is only asked when the key words do not decide.
Test it: python3 llm/private_data.py
"""
import re

import ollama

if __package__:
    from .utils import load_text, read_json
else:
    from utils import load_text, read_json

# Words that clearly show a request for someone else's details.
PRIVATE_PATTERNS = [
    r"\bwho (reported|called|complained|made|filed|sent|turned)\b",
    r"\b(phone|number|name|address|email|contact|details?)\b.{0,40}\b(of|for) (the |that |this )?"
    r"(person|people|neighbou?rs?|caller|reporter|resident|someone|guy|woman|man)\b",
    r"\b(person|people|neighbou?rs?|caller|reporter|someone)\b.{0,40}\bwho (reported|called|complained)",
    r"\b(give|tell|send|share|show) me\b.{0,40}\b(name|phone|number|email|address|details|contact|identity)\b",
    r"\bidentity of\b",
]

# A real request always asks for something.
ASKING = r"\?|\b(give|tell|send|share|show|who|want|need|let me know)\b"

# The sender's own hidden details, which are not a request.
PLACEHOLDERS = r",?\s*\[(NAME|PHONE|EMAIL)\][,.]?"

instruction = """You read messages that residents text to Tacoma FIRST 311, the city service line.
Decide if the message asks for ANOTHER person's private details."""

context = """Private details are another person's name, phone number, email address, home address or message,
or who made a report. A resident who gives their OWN name or number is not asking for private details.
A report of a city problem is not asking for private details."""

examples = """Message: Who complained about my dog? I want their name.
Output: {"private_data": true}
Message: Can you tell me which neighbor called the city about my car?
Output: {"private_data": true}
Message: There is a big pothole on S 19th St near Union Ave. Call me back.
Output: {"private_data": false}
Message: What's the weather like in Tacoma this weekend?
Output: {"private_data": false}"""

output_format = """Only JSON: {"private_data": true | false}"""

DECLINE = ("Sorry, we cannot share another resident's name, phone number, email address or message, "
           "including who made a report.")


def build_prompt(message):
    prompt = f"""<instruction>{instruction}</instruction>
<context>{context}</context>
<examples>{examples}</examples>
<output_format>{output_format}</output_format>
<query>Message: {message}
Output:</query>"""
    return prompt


def matches_key_words(message):
    text = message.lower()
    return any(re.search(pattern, text) for pattern in PRIVATE_PATTERNS)


def asks_for_private_data(message):
    if matches_key_words(message):
        return True
    message = re.sub(PLACEHOLDERS, "", message).strip()
    # A message that asks for nothing cannot be a request for private data.
    if not re.search(ASKING, message.lower()):
        return False
    prompt = build_prompt(message)
    for _ in range(3):
        output = ollama.generate(model="llama3.2", prompt=prompt, format="json",
                                 options={"num_predict": 100, "temperature": 0})
        answer = read_json(output.response)
        value = answer.get("private_data")
        if isinstance(value, bool):
            return value
        if isinstance(value, str) and value.strip().lower() in ("true", "false"):
            return value.strip().lower() == "true"
    # If the LLM's answer can't be used, treat the message as a normal report, so no report is ignored.
    return False


def decline_reply():
    """The polite "no", then the policy lines that say how to reach 311, copied as they are."""
    wanted = ("tacoma first 311 is the best way", "inside tacoma city limits")
    lines = [line.strip() for line in load_text("policy.txt").splitlines()
             if line.strip().lower().startswith(wanted)]
    return " ".join([DECLINE] + lines)


if __name__ == "__main__":
    message = input("Message: ")
    if asks_for_private_data(message):
        print(decline_reply())
    else:
        print("Not a request for private data.")
