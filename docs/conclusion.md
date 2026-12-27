# Conclusion of the project

## Question

Can we automatically identify boxing techniques using sensor movement data?

**Answer: yes, partly.** The final model recognizes 74.0% of the punch windows
in the test set. Always giving the same answer would only reach 18.1%.

## All experiments

| Experiment | Validation accuracy | Validation F1 | Test accuracy | Test F1 |
|---|---|---|---|---|
| Baseline (always the same answer) | 18.4% | 0.052 | - | - |
| **KNN, 24 features (final model)** | **82.2%** | **0.810** | **74.0%** | **0.719** |
| Random Forest, 24 features | 70.7% | 0.654 | - | - |
| KNN, without orientation | 74.1% | 0.734 | - | - |
| Random Forest, without orientation | 70.7% | 0.656 | - | - |

Only the final model has a test score, because the test set must not be used
to choose a model. The baseline was also measured on the test set (18.1%) as a
reference.

## Final model

We keep the KNN with 5 neighbors, a StandardScaler and 24 features. It had the
best validation scores, and it is easy to explain.

## What the model does well, and less well

- Uppercuts are recognized very well (F1 of 0.95 and 0.91).
- Lead_jab (F1 0.49) and Rear_hook (F1 0.59) are the weakest punches.
- The model makes 46 mistakes. In 33 of them, the technique is right but the
  hand is wrong. If we ignore the hand, the accuracy is 92.7%.
  We found this after looking at the test results, so it explains the errors.
  It is not a new score of the model.

## Optimization

We removed the sensor orientation from the features. Both hooks improved, but
the jab became worse, and the average F1 of KNN went from 0.810 to 0.734. We
did not keep this change. The orientation causes errors when the sensor moves,
but it also helps to recognize the position of the hand.

## Limitations

- The files do not say which boxer is punching. We cannot prove that the model
  works on a new boxer.
- The sensor orientation changes during some recordings.
- The dataset is small: 1,161 windows, and about 30 per punch in the test set.
- Windows are cut every 0.8 seconds, so some contain only a part of a punch.
- Calm windows were removed with a limit that we chose (300 deg/s). The model
  does not know the answer "no punch".
- The test score is lower than the validation score (74.0% and 82.2%). We
  chose the model with the validation set, and the end of the recordings may
  also be different.

## Possible improvements

- Collect data from more boxers, with an ID for each boxer.
- Always place the sensor in the same way.
- Detect the start of each punch before cutting the windows.

## What I learned

- **Python and pandas:** load several CSV files, join them, group and filter.
- **EDA:** the graphs showed the orientation problem before any model.
- **Preprocessing:** clean real problems only, and explain each decision.
- **Data leakage:** split by time, and learn the scaling on training data only.
- **Training and metrics:** accuracy can hide a weak class, so we also need
  precision, recall, F1-score and the confusion matrix.
- **Validation:** choose with the validation set, and use the test set at the end.
- **Critical thinking:** an improvement that does not work also teaches
  something.
