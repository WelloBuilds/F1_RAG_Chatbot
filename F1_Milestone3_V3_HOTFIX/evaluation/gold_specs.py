"""Question-focused gold specifications for the real Milestone 3 evaluation.

The assignment requires gold *values* to come from the correct runtime template.
This file therefore never stores factual values. It only says which returned columns
answer each curated question. The values themselves are extracted from the rows
saved by ``evaluation.build_real_items``.

``rows=0`` means use every returned row; otherwise only the leading N rows are
required. Dotted field paths address nested values such as ``fastest_stop.duration``.
``row_count=True`` scores a question whose answer is the number of returned rows.
"""
from __future__ import annotations

from typing import Any


REAL_GOLD_SPECS: dict[str, dict[str, Any]] = {
    # driver performance
    "DP01": {"fields": ["driver", "points"], "rows": 1},
    "DP02": {"fields": ["driver", "wins"], "rows": 1},
    "DP03": {"fields": ["driver", "podiums"], "rows": 1},
    "DP04": {"fields": ["driver", "points", "wins"], "rows": 0},

    # driver at circuit
    "DC01": {"fields": ["driver", "wins"], "rows": 1},
    "DC02": {"fields": ["driver", "podiums"], "rows": 1},
    "DC03": {"fields": ["driver", "average_finish"], "rows": 1},
    "DC04": {"fields": ["driver", "races", "points", "wins", "podiums", "average_finish"], "rows": 1},

    # constructor
    "CP01": {"fields": ["constructor", "points"], "rows": 1},
    "CP02": {"fields": ["constructor", "wins"], "rows": 1},
    "CP03": {"fields": ["constructor", "points", "wins", "podiums"], "rows": 0},
    "CP04": {"fields": ["constructor", "reliability_percentage"], "rows": 1},

    # head-to-head / comparisons. These questions explicitly ask for a comparison,
    # so the essential comparative statistics are required, not every retrieved field.
    "HH01": {"fields": ["driver1", "driver2", "driver1_points", "driver2_points", "driver1_wins", "driver2_wins",
                         "driver1_finished_ahead", "driver2_finished_ahead"], "rows": 1},
    "HH02": {"fields": ["driver", "points", "wins"], "rows": 0},
    "HH03": {"fields": ["driver1", "driver2", "driver1_finished_ahead", "driver2_finished_ahead"], "rows": 1},
    "HH04": {"fields": ["driver", "points", "wins", "podiums"], "rows": 0},

    # race / circuit facts
    "RC01": {"fields": ["winner"], "rows": 1},
    "RC02": {"fields": ["driver", "position"], "rows": 1},
    "RC03": {"fields": ["circuit", "location"], "rows": 1},
    "RC04": {"fields": ["Driver", "Position"], "rows": 0},

    # qualifying / grid
    "QG01": {"fields": ["Driver"], "rows": 1},
    "QG02": {"fields": ["Driver", "Poles"], "rows": 1},
    "QG03": {"fields": ["Driver", "Q3_Appearances"], "rows": 1},
    "QG04": {"fields": ["Driver", "Places_Gained"], "rows": 1},

    # pit stops
    "PS01": {"fields": ["driver", "total_stops"], "rows": 1},
    "PS02": {"fields": ["driver", "fastest_stop.duration"], "rows": 1},
    "PS03": {"fields": ["Avg_Stops"], "rows": 1},
    "PS04": {"fields": ["Constructor", "Duration"], "rows": 1},

    # season history
    "SH01": {"fields": ["driver"], "rows": 0},
    "SH02": {"fields": ["Drivers"], "rows": 1},
    "SH03": {"fields": ["Constructors"], "rows": 1},
    "SH04": {"fields": [], "rows": 0, "row_count": True},
}


def gold_spec_for(item_id: str) -> dict[str, Any] | None:
    spec = REAL_GOLD_SPECS.get(item_id)
    return dict(spec) if spec else None
