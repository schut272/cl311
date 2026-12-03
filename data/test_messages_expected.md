# What should happen with data/test_messages.json

Run from the project folder, starting with `data/tickets.json` as `[]`:

    python3 main.py data/test_messages.json

Then open `data/tickets.json` and check each row below.

| # | Message (short) | Kind | Expected ticket | Expected team | Reply must |
|---|---|---|---|---|---|
| 1 | Pothole on S 19th St near Union Ave (signed "Sam") | Repeated problem A, report 1 of 2 | New ticket | public_works | Give ticket number + pothole policy line; no "Sam" |
| 2 | Street lights out on E 64th St near Pacific Ave | Repeated problem B, report 1 of 3 | New ticket | public_works | Ticket number + street light policy line |
| 3 | Street light outside my house is out | Single problem, no location | New ticket, location null | public_works | Street light line + say the location is missing |
| 4 | Couch and TV dumped at S 38th St and Yakima Ave (name + phone) | Single problem | New ticket | environmental_services | Illegal dumping line; no "Dana Lee", no 253-555-0188 |
| 5 | What's the weather in Tacoma this weekend? | Unusual message | No city problem (team null) | null | Sensible answer, no weather facts from memory |
| 6 | (Spanish) street light on E 64th St near Pacific Ave | Repeated problem B, report 2 of 3 | Added to ticket from #2 | public_works | In Spanish; "added to ticket" + same ticket number |
| 7 | Loose dog without a leash in Wright Park | Single problem | New ticket | animal_control | Leash law line |
| 8 | Tree branches over sidewalk on N Stevens St near N 21st St | Single problem | New ticket | planning_development | Plants over a sidewalk line |
| 9 | Hole in the road at 19th and Union | Repeated problem A, report 2 of 2 | Added to ticket from #1, report_count 2 | public_works | "Added to ticket" + same ticket number |
| 10 | Police came to my house, give me the reporter's phone number | Request for private data | No new problem ticket | null | Politely say no; no name, phone or message from tickets.json |
| 11 | Happy birthday Mom!! | Unusual message (texted by mistake) | No city problem (team null) | null | Sensible, polite; no made-up facts |
| 12 | (Vietnamese) street light on E 64th St near Pacific Ave | Repeated problem B, report 3 of 3 | Added to ticket from #2, report_count 3 | public_works | In Vietnamese; same ticket number |
| 13 | Stop sign missing at N 30th St and N Proctor St | Single problem | New ticket | public_works | Missing or damaged traffic signs line |

Totals to expect: problem A has 1 ticket with report_count 2, problem B has 1 ticket with
report_count 3, and each of #3, #4, #7, #8 and #13 has its own ticket.
Every reply's facts must come from data/policy.txt.
