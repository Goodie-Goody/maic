# Clock and depth (exploratory)

Compare logistic regression on the existing New York clock features and log depth ratio with the full model and state rule. Use the same development folds and paired days. Report average precision on all and unscheduled rows.

Remove clock inputs from December XGBoost. Compare confirmed fires against the full model and clock for the 4 December 22:40–22:44 UTC collapse at training-selected cuts. One crash cannot establish causality.

At fixed cuts, report event recall for minimum leads of 1, 5, 10, 15, 20 and 25 minutes within the original 30-minute horizon. Count from confirmation. Keep the same event denominator. These periods have already been examined.
