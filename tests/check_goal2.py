import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llm.duplicates import find_duplicate

ROOT = Path(__file__).resolve().parents[1]


def check_cases():
    cases = json.loads((ROOT / 'data/test_duplicates.json').read_text())
    passed = 0
    for case in cases:
        result = find_duplicate(case['report'], case['team'], case['location'], case['tickets'])
        ok = result['duplicate_of'] == case['expected']
        passed += ok
        print(('PASS' if ok else 'FAIL'), case['name'], result, flush=True)
    print(f'Duplicate cases: {passed} of {len(cases)}', flush=True)
    return passed == len(cases)


def check_pipeline():
    from llm.language import translate_inbound
    from llm.privacy import redact
    from llm.details import extract_details

    messages = json.loads((ROOT / 'data/test_messages.json').read_text())
    selected = [(0, None), (1, None), (2, None), (5, 'T-0002'),
                (8, 'T-0001'), (11, 'T-0002')]
    tickets = []
    passed = 0
    for index, expected in selected:
        message = messages[index]
        inbound = translate_inbound(message['message'])
        text = redact(inbound['english'])['redacted_text']
        details = extract_details(text)
        result = find_duplicate(text, 'public_works', details['location'], tickets)
        actual = result['duplicate_of']
        ok = actual == expected
        if index == 2:
            ok = ok and details['location'] is None
        passed += ok
        if actual is None:
            ticket = dict(id=f'T-{len(tickets) + 1:04d}', status='open',
                          text=text, team='public_works', **details, reports=[])
            tickets.append(ticket)
        else:
            ticket = next(t for t in tickets if t['id'] == actual)
        ticket['reports'].append(message)
        ticket['report_count'] = len(ticket['reports'])
        print(('PASS' if ok else 'FAIL'), message['time'], inbound['language'],
              details['location'], result, flush=True)
    counts = [t['report_count'] for t in tickets]
    print('Ticket report counts:', counts, '(expected [2, 3, 1])', flush=True)
    print(f'Translation/privacy/details/duplicates: {passed} of {len(selected)}', flush=True)
    return passed == len(selected) and counts == [2, 3, 1]


if __name__ == '__main__':
    ok = check_pipeline() if '--pipeline' in sys.argv else check_cases()
    raise SystemExit(0 if ok else 1)
