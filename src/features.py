"""
Turn one window of sensor data into a few simple numbers (features).

The same function will be used for training and for the future application,
so both always calculate the features in the same way.
"""

from config import ACC_COLUMNS, SENSOR_COLUMNS


def calculate_features(window):
    """Return 24 features: 4 numbers for each of the 6 sensor columns."""
    features = {}
    for column in SENSOR_COLUMNS:
        features[column + "_mean"] = window[column].mean()   # average value
        features[column + "_std"] = window[column].std()     # how much it varies
        features[column + "_min"] = window[column].min()     # lowest value
        features[column + "_max"] = window[column].max()     # highest value
    return features


def remove_orientation(features):
    """Remove the effect of the sensor orientation (tested in Step 6).

    The average acceleration mostly shows how the sensor is turned compared
    with gravity. We subtract it from the min and max, then we delete it.
    Only the table is needed: nothing is learned from the data.
    """
    features = features.copy()    # do not change the original table
    for column in ACC_COLUMNS:
        mean = features[column + "_mean"]
        features[column + "_min"] = features[column + "_min"] - mean
        features[column + "_max"] = features[column + "_max"] - mean
        features = features.drop(columns=column + "_mean")
    return features
