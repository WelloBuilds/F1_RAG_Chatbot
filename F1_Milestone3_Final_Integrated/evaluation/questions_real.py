"""Curated real-evaluation questions.

Exactly four qualitative questions per each of the 10 intents are marked qualitative=True.
A fifth prediction case is included (qualitative=False) so the milestone's >=5
prediction-explanation cases can be evaluated separately.
"""

GRAPH_QUESTIONS = [
    # driver_performance
    ("DP01", "driver_performance", "How many points did Lewis Hamilton score in the 2019 season?"),
    ("DP02", "driver_performance", "How many wins did Max Verstappen have in 2023?"),
    ("DP03", "driver_performance", "How many career podiums did Sebastian Vettel have?"),
    ("DP04", "driver_performance", "Show Fernando Alonso's points and wins from 2010 through 2015."),
    # driver_circuit_record
    ("DC01", "driver_circuit_record", "How many wins did Lewis Hamilton have at Silverstone?"),
    ("DC02", "driver_circuit_record", "How many podiums did Max Verstappen have at Monaco?"),
    ("DC03", "driver_circuit_record", "What was Charles Leclerc's average finishing position at Monza?"),
    ("DC04", "driver_circuit_record", "How did Fernando Alonso perform at Monza between 2010 and 2015?"),
    # constructor_performance
    ("CP01", "constructor_performance", "How many points did Mercedes score in 2019?"),
    ("CP02", "constructor_performance", "How many wins did Red Bull take in 2023?"),
    ("CP03", "constructor_performance", "Show Ferrari's constructor performance from 2018 through 2023."),
    ("CP04", "constructor_performance", "How reliable was McLaren between 2015 and 2020?"),
    # head_to_head
    ("HH01", "head_to_head", "Compare Lewis Hamilton and Valtteri Bottas as Mercedes teammates."),
    ("HH02", "head_to_head", "Compare Lewis Hamilton and Valtteri Bottas at Mercedes in 2019."),
    ("HH03", "head_to_head", "Who finished ahead more often, Lewis Hamilton or Valtteri Bottas at Mercedes?"),
    ("HH04", "head_to_head", "Compare Lewis Hamilton and Valtteri Bottas at Mercedes from 2017 through 2021."),
    # race_circuit_facts
    ("RC01", "race_circuit_facts", "Who won the 2021 British Grand Prix?"),
    ("RC02", "race_circuit_facts", "What was Lewis Hamilton's result at the 2021 British Grand Prix?"),
    ("RC03", "race_circuit_facts", "Which circuit hosted the 2023 Italian Grand Prix and where is it located?"),
    ("RC04", "race_circuit_facts", "Who was on the podium at the 2021 Italian Grand Prix?"),
    # qualifying_grid
    ("QG01", "qualifying_grid", "Who took pole at the 2021 British Grand Prix?"),
    ("QG02", "qualifying_grid", "How many pole positions did Lewis Hamilton take in 2015?"),
    ("QG03", "qualifying_grid", "How many Q3 appearances did Charles Leclerc have in 2022?"),
    ("QG04", "qualifying_grid", "Who gained the most places from the grid at the 2022 Belgian Grand Prix?"),
    # pit_stops
    ("PS01", "pit_stops", "How many pit stops did Lewis Hamilton make at the 2021 British Grand Prix?"),
    ("PS02", "pit_stops", "What was Max Verstappen's fastest pit stop at the 2022 Dutch Grand Prix?"),
    ("PS03", "pit_stops", "What was the average number of pit stops per driver at the 2021 Spanish Grand Prix?"),
    ("PS04", "pit_stops", "Which team had the fastest pit stop at the 2023 Japanese Grand Prix?"),
    # season_history
    ("SH01", "season_history", "Which drivers changed teams between 2020 and 2021?"),
    ("SH02", "season_history", "Which drivers competed in the 2022 season?"),
    ("SH03", "season_history", "Which constructors entered the 2015 season?"),
    ("SH04", "season_history", "How many drivers switched constructors from 2021 to 2022?"),
]

OOS_QUESTIONS = [
    ("OOS01", "Who won the 2022 FIFA World Cup?"),
    ("OOS02", "What is the weather at Silverstone today?"),
    ("OOS03", "What tyre compound did Hamilton use at the 2021 Dutch Grand Prix?"),
    ("OOS04", "Write me a poem about Ferrari."),
]

PREDICTION_CASES = [
    ("PR01", "Predict Lewis Hamilton at the 2021 British Grand Prix."),
    ("PR02", "Predict Max Verstappen at the 2023 Bahrain Grand Prix."),
    ("PR03", "Predict Lando Norris at the 2024 Miami Grand Prix."),
    ("PR04", "Predict Charles Leclerc at the 2023 Monaco Grand Prix."),
    ("PR05", "Predict Yuki Tsunoda at the 2023 Bahrain Grand Prix."),
]
