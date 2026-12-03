import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from llm.details import extract_details


class DetailsTimeTests(unittest.TestCase):
    @patch('llm.details.ollama.generate')
    def test_past_action_is_not_a_time(self, generate):
        text = 'We collected trash and left it at Oak St.'
        generate.return_value = SimpleNamespace(response=json.dumps({
            'location': 'Oak St', 'when': 'We collected trash',
            'crew_needs': 'collect the trash'}))
        result = extract_details(text)
        self.assertIsNone(result['when'])
        self.assertEqual(result['location'], 'Oak St')

    @patch('llm.details.ollama.generate')
    def test_explicit_times_are_kept(self, generate):
        for when in ('yesterday', 'since Monday', 'at 9 p.m.', '2026-12-01',
                     'last winter', 'since February', 'for three days'):
            with self.subTest(when=when):
                generate.return_value = SimpleNamespace(response=json.dumps({
                    'location': 'Oak St', 'when': when, 'crew_needs': 'repair light'}))
                result = extract_details('The light at Oak St has been out ' + when + '.')
                self.assertEqual(result['when'], when)


if __name__ == '__main__':
    unittest.main()
