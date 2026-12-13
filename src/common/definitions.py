"""SurgeSight shared definitions. Module 1 owns them; every module imports them, so nobody redefines them.

Change a value here only after looking at the section 04 outputs, and tell the team.
"""

HIDDEN_CODE = -999999            # the file's code for a small count (1 to 3) hidden for privacy

# Which weekly calendar to keep (cell 04.3 shows both calendars). "Sunday" = weeks run Sunday to Saturday.
CALENDAR_DAY = "Sunday"

# Bed pressure: occupancy at or above this share of beds. 85% is a commonly used level;
# a source still has to be cited in the report. 80% and 90% are tested as checks.
PRESSURE_THRESHOLD = 0.85
ZONES = [(0.80, "Normal"), (0.85, "Watch"), (0.90, "Pressure"), (float("inf"), "Severe")]

HORIZONS = [1, 2, 4]             # forecast 1, 2 and 4 weeks ahead (1 is the main target)

# First week of the test period (decided from the reporting chart in 04.4). Weeks before it are for training.
TEST_START = "2023-07-02"

KEY_COLUMNS = ["hospital_pk", "week", "state"]
