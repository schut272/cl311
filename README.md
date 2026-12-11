# CityLink311

CityLink311 is a local AI assistant for Tacoma FIRST 311, the city's non-emergency service line. It helps residents report city problems, receive policy-based responses in their own language, check their tickets, and provide additional information through a two-way conversation. It also helps organize incoming reports into service tickets so repeated reports of the same problem can be handled together.

This is a classroom prototype, not an official City of Tacoma service. For emergencies, call 911.

## Demo

[![Watch the CityLink311 demo](docs/demo-thumbnail.png)](https://github.com/schut272/cl311/blob/phase3-resident-chat/CityLink311%20demo.mp4)

[Watch the demonstration video](https://github.com/schut272/cl311/blob/phase3-resident-chat/CityLink311%20demo.mp4). The demonstration shows residents submitting reports, providing missing information, checking ticket status, and interacting with the assistant in English and Spanish. It also demonstrates duplicate reporting and privacy-related requests.

## Capabilities

- **Report city problems:** Route reports to the appropriate city department, identify urgency, and extract the problem location, time and work needed by the crew.
- **Create and organize tickets:** Save individual reports, combine reports of the same problem into an existing open ticket, and keep track of the number of reports received.
- **Policy-based replies:** Provide ticket information and completion estimates based on the project’s Tacoma FIRST 311 policy file rather than the model's general knowledge.
- **Multilingual communication:** Identify the resident's language, translate incoming reports, and translate replies back into that language. English, Spanish and Vietnamese are represented in the test data.
- **Two-way conversations:** Maintain conversational history, answer status questions, and allow residents to add a missing location or time and correct a previously reported location.
- **Resident ticket overview:** List the city service tickets associated with the current sender, including ticket numbers, departments, statuses and problem locations. Residents can also request only their open tickets. Overview requests do not create tickets or change report counts.
- **Privacy and unusual requests:** Redact personal details before downstream report processing, check outgoing replies for private information, refuse requests for another resident's personal details, and handle messages outside the scope of 311.
- **Error handling:** Preserve reports for review when automated processing cannot be completed, rather than silently discarding them.

## Getting started

### Requirements

- Python 3
- [Ollama](https://ollama.com/)
- The `llama3.2` model

All LLM processing is performed locally through Ollama. No external LLM API key is required.

### Installation

```bash
git clone --branch phase3-resident-chat https://github.com/schut272/cl311.git
cd cl311
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
ollama pull llama3.2
```

On Windows PowerShell, activate the virtual environment with `.venv\Scripts\Activate.ps1` instead. Make sure Ollama is running before starting CityLink311. If needed, start it with `ollama serve` in a separate terminal.

## Usage

### Resident chat

```bash
python3 main.py --chat
```

Enter a sender phone number or press Enter to use the provided demo number. Use the same sender number in later chat sessions to find tickets associated with that sender. Type `quit` to exit.

Example messages:

```text
The street light outside my house is out.
It's at 1520 S 38th St.
It started last Monday.
Show me my tickets.
List my open tickets.
What's the status of T-0001?
```

The ticket ID in the final example assumes that T-0001 exists; use the ID returned by the assistant for your own report. The overview lists matching city service tickets, including shared tickets that the current sender previously reported. It does not display original resident messages or contact details.

For additional diagnostic information about conversation intents, run:

```bash
python3 main.py --chat --debug
```

### Single-message mode

```bash
python3 main.py
```

Type a report and receive a reply. This mode retains the original single-message workflow; use chat mode for follow-up questions and the ticket overview.

### Batch report processing

```bash
python3 main.py data/test_messages.json
```

The input is a JSON list of reports. Each report contains a time, sender, optional phone location and message:

```json
[
  {
    "time": "2026-12-01 09:15",
    "sender": "253-555-0142",
    "location": null,
    "message": "There is a pothole on S 19th St near Union Ave."
  }
]
```

When supplied, phone location is an object with `latitude`, `longitude`, and `accuracy_m`. It is the approximate location of the sender's phone, not necessarily the location of the reported problem.

### Batch conversations

```bash
python3 main.py --chat data/test_conversations.json
```

A conversation file is a JSON list, with each entry containing a `sender` and a `turns` list. Each turn contains a `time`, `message`, and optional `location`.

## How it works

CityLink311 coordinates a set of Python tools and local LLM calls:

1. Incoming messages are translated to English as needed and screened for personal details.
2. Conversation handling identifies whether the resident is submitting a new report or following up on existing tickets. Clear requests are handled by Python rules; the LLM can classify less explicit follow-ups using conversational history through `ollama.chat()`.
3. New reports are routed to a department and assigned urgency. The assistant extracts useful crew information and checks existing open tickets for duplicates.
4. A new ticket is created or an existing ticket is updated. The response is generated using the local policy, checked for unsupported claims, and assigned an estimated date where a suitable policy line is available.
5. Follow-up responses and ticket overviews use stored ticket information. Replies are translated as needed and checked for personal details before being returned.

The project uses `ollama.chat()` for the conversational intent model and LLM-generated resident replies. Internal tasks such as translation, routing and redaction may use `ollama.generate()`.

## Ticket storage

Tickets are stored locally in `data/tickets.json`. The program keeps the existing tickets between runs, including when processing additional batch files.

| Field | Description |
| --- | --- |
| `id` | Unique ticket identifier, such as `T-0001` |
| `status` | Ticket state, such as `open` or `needs_review` |
| `team` | Department responsible for the issue, if assigned |
| `urgency` | Urgency assigned by the routing tool |
| `location`, `when`, `crew_needs` | Information extracted from the report |
| `report_count` | Number of original reports associated with the issue |
| `reports` | Original report messages, sender details and replies |
| `related_reports` | Additional reports matched to the same issue |
| `completion_estimate` | Policy-based completion estimate, when available |
| `follow_ups` | Follow-up conversations associated with the ticket, when present |
| `processing_issues` | Recorded processing errors, when present |

An estimated completion date is not a guarantee that the city has completed the work. Business-day calculations use weekdays; the included policy does not provide a holiday calendar.

The ticket store contains original messages and sender information for the intended staff workflow. Use fictional data for testing, do not commit real resident records, and restrict access to the local file. Sender numbers in this prototype are entered by the user rather than independently authenticated.

## Testing

Run the Python unit tests from the repository root:

```bash
python3 -m unittest discover -s tests
```

Run only the resident ticket overview tests (these mock the LLM-dependent operations):

```bash
python3 -m unittest discover -s tests -p 'test_ticket_overview.py' -v
```

Validate the conversation reliability test data and run repeated conversations using Ollama:

```bash
python3 tests/reliability.py --check
python3 tests/reliability.py --runs 3
```

The reliability script backs up and restores the ticket store and saves results to `data/reliability_results.json`. The resident ticket overview tests check sender filtering, shared tickets, open-only filtering, empty results, recognized commands and whether an overview request leaves the stored tickets unchanged.

To test the original report workflow on a clean dataset, back up `data/tickets.json`, set the working file to `[]`, run `python3 main.py data/test_messages.json`, inspect the saved tickets, and restore the original file afterward. Do not run these tests against a live ticket store.

### Scripted demonstration

```bash
python3 demo_chat.py
```

The demonstration simulates residents typing messages while the real assistant generates replies. It creates a backup of the ticket store, resets the store for a full demo run, and writes a transcript to `data/demo_transcript.json`. Use a disposable test checkout or separately back up any data you need to retain.

## Project structure

```text
cl311/
├── main.py                  # Application entry point and input modes
├── demo_chat.py             # Scripted demonstration
├── score.py                 # Individual tool scoring
├── requirements.txt        # Python dependencies
├── llm/
│   ├── conversation.py      # Follow-ups, status and ticket overview
│   ├── sorter.py            # Department and urgency classification
│   ├── details.py           # Report detail extraction
│   ├── duplicates.py        # Duplicate report matching
│   ├── language.py          # Language detection and translation
│   ├── privacy.py           # Redaction and outgoing privacy checks
│   ├── private_data.py      # Private-information requests
│   ├── reply.py             # Policy-based replies
│   ├── fact_check.py        # Reply validation
│   ├── ticket_dates.py      # Completion date calculations
│   └── unusual.py           # Out-of-scope messages
├── data/                   # Policy, tickets and example inputs
└── tests/                  # Unit and reliability tests
```

## Limitations

CityLink311 is a local prototype using a JSON ticket store. It is not connected to an official city ticketing platform or live service status system. Responses depend on the local model, available ticket data and the supplied policy. Translation may fall back to English when the model cannot preserve important facts. The assistant does not authenticate sender identity or provide production-grade access controls. Ticket overview requests are recognized through supported wording and the existing translation workflow.

## Data and license

The policy summary is stored in `data/policy.txt` and is based on [Tacoma FIRST 311 Services](https://tacoma.gov/services/tacoma-first-311-services/).

`data/cases.json`: reports from SeeClickFix (seeclickfix.com), Tacoma, WA, under [CC BY-NC-SA 3.0 US](https://creativecommons.org/licenses/by-nc-sa/3.0/us/).
