"""
Turn one window of sensor data into a few simple numbers (features).

The same function will be used for training and for the future application,
so both always calculate the features in the same way.
"""

from config import SENSOR_COLUMNS


def calculate_features(window):
    """Return 24 features: 4 numbers for each of the 6 sensor columns."""
    features = {}
    for column in SENSOR_COLUMNS:
        features[column + "_mean"] = window[column].mean()   # average value
        features[column + "_std"] = window[column].std()     # how much it varies
        features[column + "_min"] = window[column].min()     # lowest value
        features[column + "_max"] = window[column].max()     # highest value
    return features
