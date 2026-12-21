# Exploratory development folds

Use v2 development data only. Reject duplicate keys and skip folds without separate fit, calibration and test periods. Count missing labels before filtering joined rows. Compare the full model with book-only and trade-only variants at fixed clock inputs.

Fit logistic calibration on validation scores. Compare with a hybrid adding negative log depth ratio. Measure test Brier score and paired daily loss differences. Compare warning recall for events lasting at least five minutes. Track depth drift against the fit period. Test lagged peer depth and local flow changes separately. These comparisons reuse past test periods.
