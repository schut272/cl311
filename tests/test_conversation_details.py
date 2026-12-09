import unittest
from unittest.mock import patch

from llm.conversation import add_detail_reply


class ConversationLocationTests(unittest.TestCase):
    @patch('llm.conversation.extract_details')
    def test_resident_can_add_location_in_followup(self, extract):
        extract.return_value = {'location': None, 'when': None}
        ticket = {
            'id': 'T-0001',
            'text': 'The streetlight outside my house is broken.',
            'location': None,
            'when': None,
            'reports': [{'sender': '253-555-0100'}],
        }

        reply = add_detail_reply(ticket, "It's at 23 Pearl St.", '253-555-0100')

        self.assertEqual(ticket['location'], '23 Pearl St')
        self.assertIn('23 Pearl St', reply)


if __name__ == '__main__':
    unittest.main()
