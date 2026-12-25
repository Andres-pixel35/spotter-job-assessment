# Freight rate prediction: report

## The data

| What I found | What I did |
|---|---|
| 292 negative weights, with otherwise normal values | Took the absolute value |
| 300 missing weights | Filled with the median of the same equipment |
| 374 missing `market_index` values | Filled with the median of the same day of the month |
| Wrong coordinates: both ends match their city in only 27 loads, and at least 10 of the 64 cities are placed in the sea (Boston, Providence and Los Angeles, for example) | Dropped the coordinates |
| Cities without a state: 48 of the 64 names exist in more than one state (Columbia, Richmond, Madison...) | Dropped the city names |
| No units for distance or weight | Assumed miles and pounds, the units `score.py` shows for the December load |
| 677 loads with extreme prices | Kept them (see below) |

The model uses distance, equipment, weight, `market_index`, `quote_signal` and the day of the month. What I left out, and why:

- **City names:** besides being ambiguous without a state, they added complexity without improving the model much.
- **Month:** with only one year of data, the other months say nothing about what December is like.
- **Weekday:** I tested it, and the day of the month gave a lower RMSE.

### Extreme prices

I compared each posted rate with the price expected from the load's other features:

- Normal loads cost between 0.8 and 1.2 times the expected price.
- 340 loads cost between 2 and 6 times the expected price, and 337 cost less than half of it.
- There is nothing in between. Real price changes would normally fill those gaps, so these loads are probably errors.

I can't prove it, though: they aren't related to the missing values, the month, the equipment or the distance. So I tested the model with and without them in the training data. Both rows are scored on every test load, including the extreme ones:

| Trained on | Test MAE | Test RMSE |
|---|---|---|
| **All loads** | **135** | **641** |
| Without the extreme loads | 149 | 646 |

Removing them didn't help, so I kept them.

## Split and validation

The model has to predict future loads, so I split by date and not at random:

- **Train:** January 1 to August 31 (38,477 loads, 80%).
- **Test:** September 1 to October 31 (9,523 loads, 20%).

I chose the model settings with 5-fold cross-validation inside the train set. Each fold trains on the past and validates on the next 40 days. No day is in both parts, and the medians are computed again in each fold, so nothing leaks from the future.

After measuring the test error, I trained the final model again with the same settings on all the labeled data, January to October. That is the model behind the predictions.

## Results

I decided to use linear regression due to the high linear correlation than exists between the features and the label, specially distance that had in the training set a positive R pearson of 0.98.
Then, I tried to use a bit more complex model, random forest in this case, to see if they could improve the model, which Gradient boosting did without adding a lot of extra time to make preditions so I deem worth the trade off. 

In the linear model I decide to neither use Lasso nor Ridge due to the few features the model has.

On the test set, in dollars:

| Model | MAE | RMSE |
|---|---|---|
| Baseline (always the median) | 1,149 | 1,569 |
| Linear regression | 165 | 652 |
| Gradient boosting, default settings | 154 | 648 |
| **Gradient boosting, tuned** | **135** | **641** 

I chose the tuned gradient boosting model because it has the lowest error. Its R² is 0.82 on the test set and 0.84 on average in cross-validation.

RMSE is much higher than MAE because of the extreme prices: the linear model was more than $10,000 too low on 12 loads.

## December prediction

The predicted rate stays between $858 and $896.

![December 2025 predicted load rate](../scorer_results/candidate_december.png)
