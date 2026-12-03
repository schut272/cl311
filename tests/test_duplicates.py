import copy
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from llm.duplicates import find_duplicate


class DuplicateTests(unittest.TestCase):
    def setUp(self):
        self.tickets = [
            {'id': 'T-0001', 'status': 'closed', 'team': 'public_works',
             'location': 'Oak and 6th', 'text': 'Pothole at Oak and 6th'},
            {'id': 'T-0002', 'status': 'open', 'team': 'public_works',
             'location': 'Oak and 6th', 'text': 'Pothole at Oak and 6th'},
        ]

    def decide(self, **kwargs):
        args = dict(report='Hole in the road at Oak and 6th', team='public_works',
                    location='Oak and 6th', tickets=self.tickets)
        args.update(kwargs)
        return find_duplicate(**args)

    @patch('llm.duplicates.ollama.generate')
    def test_closed_ticket_is_not_an_option(self, generate):
        generate.return_value = SimpleNamespace(response='{"ticket": 1}')
        self.assertEqual(self.decide(), {'duplicate_of': 'T-0002'})

    @patch('llm.duplicates.ollama.generate')
    def test_no_candidates_never_calls_model(self, generate):
        for change in ({'tickets': []}, {'location': None}, {'team': None},
                       {'location': 'Pine and 20th'}, {'team': 'animal_control'},
                       {'tickets': self.tickets[:1]}):
            with self.subTest(change=change):
                self.assertEqual(self.decide(**change), {'duplicate_of': None})
        generate.assert_not_called()

    @patch('llm.duplicates.ollama.generate')
    def test_zero_means_a_new_problem(self, generate):
        generate.return_value = SimpleNamespace(response='{"ticket": 0}')
        self.assertEqual(self.decide(), {'duplicate_of': None})

    @patch('llm.duplicates.ollama.generate')
    def test_invalid_results_never_select_a_ticket(self, generate):
        for invalid in ('{"ticket": true}', '{"ticket": -1}', '{"ticket": 2}',
                        '{"ticket": "1"}', '{"ticket": 1, "extra": "x"}',
                        '[]', '{', '{}'):
            with self.subTest(invalid=invalid):
                generate.reset_mock()
                generate.return_value = SimpleNamespace(response=invalid)
                with self.assertRaises(ValueError):
                    self.decide()
                self.assertEqual(generate.call_count, 3)

    @patch('llm.duplicates.ollama.generate')
    def test_retry_can_recover(self, generate):
        generate.side_effect = [SimpleNamespace(response='{"ticket": 99}'),
                                SimpleNamespace(response='{"ticket": 1}')]
        self.assertEqual(self.decide(), {'duplicate_of': 'T-0002'})
        self.assertEqual(generate.call_count, 2)

    @patch('llm.duplicates.ollama.generate')
    def test_raw_reports_are_not_sent_and_tickets_are_not_changed(self, generate):
        self.tickets[1]['reports'] = [{'sender': '253-555-0199', 'message': 'Private Name'}]
        before = copy.deepcopy(self.tickets)
        generate.return_value = SimpleNamespace(response='{"ticket": 1}')
        self.decide()
        prompt = generate.call_args.kwargs['prompt']
        self.assertNotIn('253-555-0199', prompt)
        self.assertNotIn('Private Name', prompt)
        self.assertEqual(self.tickets, before)


if __name__ == '__main__':
    unittest.main()
