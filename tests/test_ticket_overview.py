"""Focused tests for the resident ticket overview; no running Ollama needed."""
import copy
import unittest
from unittest.mock import patch

from llm.conversation import LIST_TICKETS, handle_followup, list_tickets_reply


class TicketOverviewTests(unittest.TestCase):
    def setUp(self):
        self.sender = "253-555-0100"
        self.other = "253-555-0199"
        self.tickets = [
            {"id": "T-0001", "team": "public_works", "status": "open",
             "location": "1520 S 38th St", "report_count": 2,
             "reports": [{"sender": self.sender, "message": "Private original message"},
                         {"sender": self.other, "message": "Another original message"}]},
            {"id": "T-0002", "team": "animal_control", "status": "open",
             "location": "Wright Park", "report_count": 1,
             "reports": [{"sender": self.other}]},
            {"id": "T-0003", "team": "environmental_services", "status": "needs_review",
             "location": None, "report_count": 1, "reports": [{"sender": self.sender}]},
            {"id": "T-0004", "team": None, "status": "open", "report_count": 1,
             "reports": [{"sender": self.sender}]},
        ]

    def test_supported_requests(self):
        for message in ("Show me my tickets", "Show me all my reports",
                        "List my open tickets", "How many tickets do I have",
                        "What issues have I reported", "Can you show me all of my tickets"):
            with self.subTest(message=message):
                self.assertIsNotNone(LIST_TICKETS.fullmatch(message))

    def test_unrelated_requests_do_not_match(self):
        for message in ("Who reported this", "Show me another resident's tickets",
                        "Show me my tickets and their phone numbers",
                        "There is a new pothole on Pearl St"):
            with self.subTest(message=message):
                self.assertIsNone(LIST_TICKETS.fullmatch(message))

    def test_only_own_city_tickets_and_no_private_messages(self):
        reply = list_tickets_reply(self.tickets, self.sender)
        self.assertIn("You have 2 city service tickets", reply)
        self.assertIn("T-0001", reply)
        self.assertIn("T-0003", reply)
        self.assertIn("Location needed", reply)
        self.assertNotIn("T-0002", reply)
        self.assertNotIn("T-0004", reply)
        self.assertNotIn(self.sender, reply)
        self.assertNotIn(self.other, reply)
        self.assertNotIn("original message", reply)

    def test_open_only(self):
        reply = list_tickets_reply(self.tickets, self.sender, open_only=True)
        self.assertIn("You have 1 open city service ticket", reply)
        self.assertIn("T-0001", reply)
        self.assertNotIn("T-0003", reply)

    def test_no_tickets(self):
        reply = list_tickets_reply(self.tickets, "253-555-0188")
        self.assertIn("do not have any city service tickets", reply)
        self.assertNotIn("T-0001", reply)

    def test_shared_ticket_is_visible_to_both_reporters(self):
        self.assertIn("T-0001", list_tickets_reply(self.tickets, self.sender))
        self.assertIn("T-0001", list_tickets_reply(self.tickets, self.other))

    def test_overview_does_not_create_or_modify_tickets(self):
        before = copy.deepcopy(self.tickets)
        message = "Show me my tickets."
        history = []
        report = {"time": "2026-12-10 20:00", "sender": self.sender,
                  "location": None, "message": message}
        with patch("llm.conversation.load_data", return_value=self.tickets), \
             patch("llm.conversation.save_data") as save, \
             patch("llm.conversation.translate_inbound", return_value={"english": message, "language": "English"}), \
             patch("llm.conversation.redact", return_value={"redacted_text": message, "items": []}), \
             patch("llm.conversation.translate_reply", side_effect=lambda text, lang: {"translated_reply": text}), \
             patch("llm.conversation.keep_private", side_effect=lambda text, items: text):
            result = handle_followup(report, history)
        self.assertEqual(result["intent"], "list_tickets")
        self.assertIsNone(result["ticket_id"])
        self.assertIn("T-0001", result["reply"])
        self.assertEqual(self.tickets, before)
        self.assertEqual(len(history), 2)
        save.assert_not_called()

    def test_no_ticket_request_does_not_become_new_report(self):
        message = "Show me my tickets."
        report = {"time": "2026-12-10 20:00", "sender": "253-555-0188",
                  "location": None, "message": message}
        with patch("llm.conversation.load_data", return_value=self.tickets), \
             patch("llm.conversation.save_data") as save, \
             patch("llm.conversation.translate_inbound", return_value={"english": message, "language": "English"}), \
             patch("llm.conversation.redact", return_value={"redacted_text": message, "items": []}), \
             patch("llm.conversation.translate_reply", side_effect=lambda text, lang: {"translated_reply": text}), \
             patch("llm.conversation.keep_private", side_effect=lambda text, items: text):
            result = handle_followup(report, [])
        self.assertEqual(result["intent"], "list_tickets")
        self.assertIsNone(result["ticket_id"])
        self.assertIn("do not have any", result["reply"])
        save.assert_not_called()

    def test_translated_request_uses_existing_translation(self):
        english = "Show me my tickets."
        report = {"time": "2026-12-10 20:00", "sender": self.sender,
                  "location": None, "message": "Muéstrame mis reportes."}
        with patch("llm.conversation.load_data", return_value=self.tickets), \
             patch("llm.conversation.translate_inbound", return_value={"english": english, "language": "Spanish"}), \
             patch("llm.conversation.redact", return_value={"redacted_text": english, "items": []}), \
             patch("llm.conversation.translate_reply", return_value={"translated_reply": "Tiene 2 reportes: T-0001 y T-0003."}) as translate, \
             patch("llm.conversation.keep_private", side_effect=lambda text, items: text):
            result = handle_followup(report, [])
        self.assertEqual(result["intent"], "list_tickets")
        self.assertEqual(translate.call_args.args[1], "Spanish")
        self.assertIn("T-0001", result["reply"])


if __name__ == "__main__":
    unittest.main()
