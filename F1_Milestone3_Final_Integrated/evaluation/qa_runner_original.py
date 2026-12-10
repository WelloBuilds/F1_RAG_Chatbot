"""Run the 30 Milestone 3 QA scenarios through the assistant entry point.

Run from the project directory after activating the virtual environment:
    python qa_runner.py

Each input is only a natural-language message. This file does not perform
NLU, retrieval, answer generation, or pass/fail evaluation itself.
"""

from pprint import pprint

# Member 1's current public entry point.
# Member 4 should connect this entry point to Member 2 retrieval and Member 3
# answer generation. If the integrated function has a different name/module,
# only change this import line.
from nlu import analyze as run_assistant


# Each tuple is one QA case. Follow-up cases contain the setup turn followed
# by the follow-up turn, so both messages are sent in order through one session.
QA_CASES = [
    # Supported questions (20)
    ("QA01", ["How many points did Lewis Hamilton score in the 2021 season?"]),
    ("QA02", ["What are Sebastian Vettel's career statistics?"]),
    ("QA03", ["Show Fernando Alonso's points and wins year by year from 2010 to 2015."]),
    ("QA04", ["How many wins and podiums does Lewis Hamilton have at Silverstone?"]),
    ("QA05", ["How many points did Mercedes score in the 2021 constructors' season?"]),
    ("QA06", ["Show Red Bull's constructor points, wins, and podiums from 2018 through 2021."]),
    ("QA07", ["How reliable was Williams between 2014 and 2021?"]),
    ("QA08", ["Who finished ahead more often, Lando Norris or Daniel Ricciardo at McLaren?"]),
    ("QA09", ["Compare Lewis Hamilton and Valtteri Bottas as Mercedes teammates in 2021."]),
    ("QA10", ["Compare Fernando Alonso and Felipe Massa at Ferrari from 2010 to 2013."]),
    ("QA11", ["Who won the 2021 British Grand Prix?"]),
    ("QA12", ["What was Lewis Hamilton's finishing result at the 2021 British Grand Prix?"]),
    ("QA13", ["Which circuit hosted the 2021 British Grand Prix, and where is it located?"]),
    ("QA14", ["What was Max Verstappen's qualifying position compared with his race finish at the 2021 British Grand Prix?"]),
    ("QA15", ["Which driver set the fastest lap at the 2021 British Grand Prix?"]),
    ("QA16", ["How many pit stops did Lewis Hamilton make at the 2021 British Grand Prix?"]),
    ("QA17", ["What was Charles Leclerc's pit-stop count and average stop duration at the 2023 Italian Grand Prix?"]),
    ("QA18", ["Did Lewis Hamilton switch teams between the 2012 and 2013 seasons?"]),
    ("QA19", ["Which drivers joined Ferrari between the 2020 and 2021 seasons?"]),
    ("QA20", ["How many wins did Max Verstappen have at Monaco?"]),

    # Ambiguous names (3)
    ("QA21", ["How many career wins did Schumacher have?"]),
    ("QA22", ["What were Rosberg's career statistics?"]),
    ("QA23", ["How many podiums did Villeneuve score in his career?"]),

    # Follow-ups (3 scenarios, each with its context-setting turn)
    ("QA24", [
        "How many points did Lewis Hamilton score in 2021?",
        "And in 2020?",
    ]),
    ("QA25", [
        "How many points did Mercedes score in 2020?",
        "And in 2021?",
    ]),
    ("QA26", [
        "What was Lewis Hamilton's result at the 2021 British Grand Prix?",
        "And at the 2021 Monaco Grand Prix?",
    ]),

    # Out of scope (2)
    ("QA27", ["Who won the 2022 FIFA World Cup?"]),
    ("QA28", ["What is the weather in Cairo today?"]),

    # Empty-result cases (2)
    ("QA29", ["How many points did Lewis Hamilton score in the 1950 season?"]),
    ("QA30", ["How reliable was Williams between 1950 and 1955?"]),
]


assert len(QA_CASES) == 30, f"Expected 30 QA cases, got {len(QA_CASES)}"


def main():
    total_turns = sum(len(turns) for _, turns in QA_CASES)
    print("=" * 88)
    print("MILESTONE 3 — END-TO-END QA RUNNER")
    print(f"Running {len(QA_CASES)} QA cases across {total_turns} messages")
    print("The output below is whatever the assistant entry point returns.")
    print("=" * 88)

    for case_id, turns in QA_CASES:
        for turn_number, question in enumerate(turns, start=1):
            print("\n" + "=" * 88)
            label = f"{case_id}" if len(turns) == 1 else f"{case_id} — turn {turn_number}/{len(turns)}"
            print(f"{label}: {question}")
            print("OUTPUT:")

            try:
                output = run_assistant(question)
                pprint(output, sort_dicts=False, width=110)
            except Exception as error:
                print(f"ERROR: {type(error).__name__}: {error}")

    print("\n" + "=" * 88)
    print(f"Finished: {len(QA_CASES)} QA cases | {total_turns} messages")
    print("=" * 88)


if __name__ == "__main__":
    main()
