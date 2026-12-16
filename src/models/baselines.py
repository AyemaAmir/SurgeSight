"""Simple guesses. A model only counts if it beats these on weeks it has never seen."""

LAST = {"admissions": "adm_last", "occupancy": "occ_last"}
AVERAGE = {"admissions": "adm_roll4", "occupancy": "occ_roll4"}


def last_value(df, target, train):
    """Same as this week. If this week is blank: the last known value (up to a year back), and for the few
    hospitals that never reported one, the typical training value."""
    column = df[LAST[target]]
    return column.fillna(df[AVERAGE[target]]).fillna(column[train].median())


def average_4_weeks(df, target, train):
    return df[AVERAGE[target]].fillna(last_value(df, target, train))
