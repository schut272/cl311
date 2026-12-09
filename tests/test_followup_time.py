import unittest

from llm.conversation import TIME_UPDATE, add_detail_reply
from llm.language import looks_english


class FollowupTimeTests(unittest.TestCase):
    def setUp(self):
        self.ticket = {"id": "T-0001", "when": None, "location": "28 Pine St",
                       "reports": [{"sender": "owner"}]}

    def test_clock_time_only_fills_time(self):
        text = "It started at 9 p. m."
        when = TIME_UPDATE.fullmatch(text)["when"]
        reply = add_detail_reply(self.ticket, text, "owner", when=when)
        self.assertIn("T-0001", reply)
        self.assertIn("9", self.ticket["when"])
        self.assertEqual(self.ticket["location"], "28 Pine St")

    def test_other_resident_cannot_set_time(self):
        add_detail_reply(self.ticket, "It started last Monday.", "other", when="last Monday")
        self.assertIsNone(self.ticket["when"])

    def test_existing_time_is_preserved(self):
        self.ticket["when"] = "yesterday"
        reply = add_detail_reply(self.ticket, "It started today.", "owner", when="today")
        self.assertIn("yesterday", reply)
        self.assertEqual(self.ticket["when"], "yesterday")

    def test_report_with_time_is_not_a_time_only_update(self):
        self.assertIsNone(TIME_UPDATE.fullmatch("It started yesterday. Another tree fell."))

    def test_shared_words_dont_mark_spanish_as_english(self):
        self.assertFalse(looks_english("No me aparece el estado."))
        self.assertTrue(looks_english("Is my ticket open?"))
