import copy
import unittest
from datetime import date

from llm.ticket_dates import add_business_days, merge_missing_details, with_completion_estimate

POLICY = ('Reports about potholes and street repair go to Public Works. '
          'The estimated completion time is 5 business days.')


class TicketDateTests(unittest.TestCase):
    def test_weekend_is_skipped(self):
        self.assertEqual(add_business_days(date(2026, 12, 4), 1), date(2026, 12, 7))

    def test_repeat_keeps_date_and_reduces_wait(self):
        ticket = {'id': 'T-0001', 'status': 'open', 'reports': []}
        first = with_completion_estimate('Your ticket number is T-0001. ' + POLICY,
                                         ticket, '2026-12-01 09:15')
        self.assertIn('5 business days', first)
        self.assertIn('2026-12-08', first)
        saved = copy.deepcopy(ticket['completion_estimate'])
        ticket['reports'].append({'time': '2026-12-01 09:15'})
        repeat = with_completion_estimate('Your report was added to ticket T-0001. ' + POLICY,
                                          ticket, '2026-12-04 17:30', True)
        self.assertIn('existing ticket T-0001', repeat)
        self.assertIn('2 business days', repeat)
        self.assertIn('2026-12-08', repeat)
        self.assertEqual(ticket['completion_estimate'], saved)

    def test_existing_ticket_uses_first_report_time(self):
        ticket = {'reports': [{'time': '2026-12-01 09:15'}]}
        reply = with_completion_estimate(POLICY, ticket, '2026-12-04 17:30', True)
        self.assertIn('2 business days', reply)
        self.assertEqual(ticket['completion_estimate']['date'], '2026-12-08')

    def test_overdue_ticket_does_not_restart_the_clock(self):
        ticket = {'reports': [{'time': '2026-12-01 09:15'}]}
        reply = with_completion_estimate(POLICY, ticket, '2026-12-10 10:00', True)
        self.assertIn('original estimated completion date was 2026-12-08', reply)
        self.assertIn('still open', reply)
        self.assertNotIn('5 business days', reply)

    def test_no_estimate_from_fallback_or_invented_policy(self):
        for reply in ('Your ticket number is T-0001.', POLICY.replace('5 business', '2 business')):
            ticket = {'reports': []}
            self.assertEqual(with_completion_estimate(reply, ticket, '2026-12-01 09:15'), reply)
            self.assertNotIn('completion_estimate', ticket)

    def test_invalid_date_does_not_invent_an_estimate(self):
        ticket = {'reports': []}
        self.assertEqual(with_completion_estimate(POLICY, ticket, 'unknown'), POLICY)
        self.assertNotIn('completion_estimate', ticket)

    def test_merge_fills_missing_details_without_replacing_existing_ones(self):
        ticket = {'location': 'Oak St', 'when': None, 'crew_needs': 'repair light'}
        merge_missing_details(ticket, {'location': 'Pine St', 'when': 'since Monday',
                                      'crew_needs': 'different wording'})
        self.assertEqual(ticket, {'location': 'Oak St', 'when': 'since Monday',
                                  'crew_needs': 'repair light'})


if __name__ == '__main__':
    unittest.main()
