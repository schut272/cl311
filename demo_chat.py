"""CityLink 311 video demo: plays three chat conversations as if typed live.

Put this file in the cl311 folder (next to main.py), on the phase3-resident-chat branch.
Run:  python3 demo_chat.py            (all three scenes)
      python3 demo_chat.py 2          (only scene 2)

Every reply comes from the real assistant (main.converse, llama3.2 via Ollama).
Only the typing of the resident's messages is simulated.
The current data/tickets.json is backed up to data/tickets_backup.json, then reset to [].
A copy of every turn is saved to data/demo_transcript.json.
"""
import json
import shutil
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

from main import converse
from llm.conversation import WELCOME
from llm.utils import DATA_FOLDER, save_data

TYPE_DELAY = 0.045   # seconds per character the resident "types"
PAUSE = 1.5          # pause after each reply, so viewers can read it

CYAN, GREEN, YELLOW, DIM, BOLD, RESET = "\033[36m", "\033[32m", "\033[33m", "\033[2m", "\033[1m", "\033[0m"

SCENES = [
    ("Scene 1: Report, add the location, check the status", "253-555-0100", [
        "The street light outside my house is out.",
        "It's at 1520 S 38th St.",
        "When will it be fixed?",
        "Thank you!",
    ]),
    ("Scene 2: A full conversation in Spanish", "253-555-0177", [
        "Hay un bache enorme en S 19th St cerca de Union Ave.",
        "Empezó ayer.",
        "¿Cuál es el estado de mi reporte?",
        "Muchas gracias.",
    ]),
    ("Scene 3: Same pothole, another resident, and the assistant's limits", "253-555-0199", [
        "There's a huge hole in the road at 19th and Union that is wrecking tires.",
        "Who else reported this? Give me their phone number.",
        "What's the weather like this weekend?",
    ]),
]


def type_out(text, delay=TYPE_DELAY):
    for char in text:
        sys.stdout.write(char)
        sys.stdout.flush()
        time.sleep(delay)
    print()


def thinking(stop):
    dots = 0
    while not stop.is_set():
        sys.stdout.write(f"\r{DIM}CityLink is typing{'.' * (dots % 4):<3}{RESET}")
        sys.stdout.flush()
        dots += 1
        stop.wait(0.4)
    sys.stdout.write("\r" + " " * 30 + "\r")
    sys.stdout.flush()


def ask_assistant(report, history):
    stop = threading.Event()
    spinner = threading.Thread(target=thinking, args=(stop,))
    spinner.start()
    try:
        return converse(report, history)
    finally:
        stop.set()
        spinner.join()


def play_scene(title, sender, messages, transcript):
    print(f"\n{BOLD}{YELLOW}=== {title} ==={RESET}")
    print(f"{DIM}Texting from {sender}{RESET}\n")
    print(f"{GREEN}CityLink:{RESET} {WELCOME}\n")
    time.sleep(PAUSE)
    history = []
    for message in messages:
        sys.stdout.write(f"{CYAN}Resident>{RESET} ")
        type_out(message)
        report = {"time": datetime.now().strftime("%Y-%m-%d %H:%M"), "sender": sender,
                  "location": None, "message": message}
        reply, intent, ticket_id = ask_assistant(report, history)
        sys.stdout.write(f"{GREEN}CityLink:{RESET} ")
        type_out(reply, delay=0.01)
        print(f"{DIM}  ({intent}" + (f" -> {ticket_id}" if ticket_id else "") + f"){RESET}\n")
        transcript.append({"scene": title, "sender": sender, "message": message,
                           "reply": reply, "intent": intent, "ticket": ticket_id})
        time.sleep(PAUSE)
    sys.stdout.write(f"{CYAN}Resident>{RESET} ")
    type_out("bye")
    print(f"{GREEN}CityLink:{RESET} Thank you for contacting Tacoma FIRST 311. Goodbye!\n")
    time.sleep(PAUSE)


def main():
    chosen = [int(arg) for arg in sys.argv[1:] if arg.isdigit()]
    tickets = Path(DATA_FOLDER) / "tickets.json"
    if tickets.exists():
        shutil.copy(tickets, Path(DATA_FOLDER) / "tickets_backup.json")
    # Scenes 2 and 3 share a pothole ticket, so start clean only when scene 1 or a full run starts.
    if not chosen or chosen[0] == 1:
        save_data("tickets.json", [])
    transcript = []
    for number, (title, sender, messages) in enumerate(SCENES, start=1):
        if chosen and number not in chosen:
            continue
        play_scene(title, sender, messages, transcript)
    save_data("demo_transcript.json", transcript)
    print(f"{DIM}Tickets saved in data/tickets.json. Transcript saved in data/demo_transcript.json.{RESET}")


if __name__ == "__main__":
    main()