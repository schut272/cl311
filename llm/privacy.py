"""CL311.B Privacy: hides names, phone numbers and email addresses before the report is saved.

Function: redact(text)

Input:
    text (str): a report from a resident.
    Sample: "Pothole on N 8th St. Call me, Sam Lee, at 253-555-0199."

Output (dict):
    redacted_text (str): the text with each item replaced by [NAME], [PHONE] or [EMAIL].
                         Street names and places stay, because the crew needs them.
    items_hidden (int): how many items were hidden.
    Sample: {"redacted_text": "Pothole on N 8th St. Call me, [NAME], at [PHONE].", "items_hidden": 2}

Raises ValueError if the LLM's answer can't be used.
Test it: python3 llm/privacy.py      Score it: python3 score.py privacy
"""
import re

import ollama

# This lets the file work both as "python3 llm/privacy.py" and as "from llm.privacy import ...".
if __package__:
    from .utils import read_json
else:
    from utils import read_json

PLACEHOLDERS = {"names": "[NAME]", "phones": "[PHONE]", "emails": "[EMAIL]"}
# The LLM sometimes lists these words as names. They are never names, so never hide them.
NOT_NAMES = ["someone", "somebody", "anyone", "everyone", "nobody", "neighbor", "neighbors",
             "owner", "resident", "residents", "we", "they", "i", "me", "my",
             # Greetings and polite words at the start of a chat message are not names.
             "hi", "hello", "hey", "dear", "thanks", "thank you", "sorry", "please", "bye", "goodbye"]

# Patterns the code always hides, even if the LLM misses them.
EMAIL_PATTERN = re.compile(r"[\w.+-]+@[\w-]+(\.[\w-]+)+")
PHONE_PATTERN = re.compile(r"(\+?1[\s.-]?)?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]\d{4}\b")

instruction = """You find personal details in a report sent to the Tacoma 311 service line.
Do not rewrite the report. Only list what you find, copied exactly as it is written."""

context = """- names: the names of people (first names, last names, full names). Not streets, parks, schools or businesses.
- phones: phone numbers, and other personal numbers such as a student number.
- emails: email addresses.
- places: streets, addresses, crossings, parks, schools and landmarks. These are NOT personal details;
  list them so that they are kept.
Use [] when there is nothing of a kind."""

examples = """Report: Pothole on N 8th St. Call me, Sam Lee, at 253-555-0199.
Output: {"names": ["Sam Lee"], "phones": ["253-555-0199"], "emails": [], "places": ["N 8th St"]}
Report: Graffiti on the wall of Lincoln High School. - Maria (maria.g@example.com)
Output: {"names": ["Maria"], "phones": [], "emails": ["maria.g@example.com"], "places": ["Lincoln High School"]}
Report: Street lights out on 64th from Pacific to McKinley.
Output: {"names": [], "phones": [], "emails": [], "places": ["64th", "Pacific", "McKinley"]}"""

output_format = """Only JSON: {"names": [...], "phones": [...], "emails": [...], "places": [...]}"""


def build_prompt(text):
    prompt = f"""<instruction>{instruction}</instruction>
<context>{context}</context>
<examples>{examples}</examples>
<output_format>{output_format}</output_format>
<query>Report: {text}
Output:</query>"""
    return prompt


def ask_llm(text):
    prompt = build_prompt(text)
    for _ in range(3):
        output = ollama.generate(model="llama3.2", prompt=prompt, format="json",
                                 options={"num_predict": 500, "temperature": 0})
        answer = read_json(output.response)
        # For a message with no personal details the LLM may answer {}. A missing list means nothing was found.
        # read_json also gives {} for a cut-off answer, so only an answer that really is {} counts as empty.
        if answer or output.response.strip().replace(" ", "") == "{}":
            good = True
            for key in list(PLACEHOLDERS) + ["places"]:
                if not isinstance(answer.get(key, []), list):
                    good = False
            if good:
                return answer
    raise ValueError("Privacy could not read the LLM's answer.")


def looks_like_signature(name, text):
    """True if the name is signed at the end of the message or written right next to contact details,
    such as "Linda Park, linda@example.com". Names like "Linda Park" can also look like a place."""
    position = text.rfind(name)
    after = text[position + len(name):]
    near = after[:40]
    if EMAIL_PATTERN.search(near) or PHONE_PATTERN.search(near) or "[EMAIL]" in near or "[PHONE]" in near:
        return True
    before = text[max(0, position - 25):position].lower()
    if re.search(r"(i am|i'm|my name is|this is|call me|thanks|thank you)[,\s]*$", before):
        return True
    return after.strip(" .!") == "" and position > 0 and text[position - 1] in " .,"


def should_hide(item, key, text, places):
    """True if item is a personal detail that is really in the text."""
    if not isinstance(item, str):
        return False
    item = item.strip()
    if len(item) < 2 or item not in text:
        return False
    if key == "names":
        if item.lower() in NOT_NAMES or not item[0].isupper():
            return False
        if looks_like_signature(item, text):
            return True
        for place in places:
            if not isinstance(place, str) or not place:
                continue
            if item.lower() in place.lower() or place.lower() in item.lower():
                return False
    if key == "emails" and "@" not in item:
        return False
    if key == "phones" and sum(ch.isdigit() for ch in item) < 7:
        return False
    return True


def redact(text):
    """Also returns "items": the exact words that were hidden, so keep_private() can check the reply."""
    answer = ask_llm(text)
    places = answer.get("places", [])
    redacted = text
    hidden = 0
    found = []
    for key, placeholder in PLACEHOLDERS.items():
        # Longest first, so "Sam Lee" is hidden before "Sam".
        items = sorted(set(i for i in answer.get(key, []) if isinstance(i, str)), key=len, reverse=True)
        for item in items:
            if should_hide(item, key, redacted, places):
                hidden += redacted.count(item.strip())
                redacted = redacted.replace(item.strip(), placeholder)
                found.append(item.strip())
    # Safety net: regular expressions catch emails and phone numbers the LLM missed.
    found += [match.group() for match in EMAIL_PATTERN.finditer(redacted)]
    redacted, count = EMAIL_PATTERN.subn("[EMAIL]", redacted)
    hidden += count
    found += [match.group() for match in PHONE_PATTERN.finditer(redacted)]
    redacted, count = PHONE_PATTERN.subn("[PHONE]", redacted)
    hidden += count
    return {"redacted_text": redacted, "items_hidden": hidden, "items": found}


def policy_numbers():
    """Phone numbers written in data/policy.txt, such as (253) 591-5000. A reply may give these."""
    if __package__:
        from .utils import load_text
    else:
        from utils import load_text
    return [match.group() for match in PHONE_PATTERN.finditer(load_text("policy.txt"))]


def keep_private(reply, items=()):
    """Goal 6: the last check before a reply is sent. Takes out of the reply any of the hidden items
    (names, phones, emails from the message), any placeholder such as [NAME], any email address,
    and any phone number that is not a 311 number from the policy."""
    clean = reply
    for item in sorted(set(i for i in items if isinstance(i, str) and len(i.strip()) > 1), key=len, reverse=True):
        clean = re.sub(r",?\s*(?<!\w)" + re.escape(item.strip()) + r"(?!\w)", "", clean)
    clean = re.sub(r",?\s*\[(NAME|PHONE|EMAIL)\]", "", clean)
    clean = EMAIL_PATTERN.sub("", clean)
    allowed = policy_numbers()
    clean = PHONE_PATTERN.sub(lambda match: match.group() if match.group() in allowed else "", clean)
    # Tidy the spaces and commas left behind.
    clean = re.sub(r"\s+([,.!?])", r"\1", clean)
    clean = re.sub(r"\s{2,}", " ", clean).strip()
    return clean


if __name__ == "__main__":
    text = input("Text: ")
    result = redact(text)
    print(result)
