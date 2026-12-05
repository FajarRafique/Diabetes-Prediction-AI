"""
report_values.py - the numbers printed in the written report, kept here only so the scripts can
print "report vs this code" side by side. They are NOT used to train or tune anything.
Columns: accuracy, precision, recall, F1, ROC-AUC (percent).
"""
REPORT_TABLE2 = {
    "Logistic Regression":       (84.91, 55.08, 17.42, 26.47, 80.89),
    "Logistic Regression + ROS": (80.69, 40.82, 53.11, 46.16, 80.93),
    "Random Forest":             (84.75, 52.96, 19.09, 28.06, 79.11),
    "Random Forest + ROS":       (83.72, 46.51, 29.39, 36.01, 79.05),
    "XGBoost":                   (85.25, 58.24, 19.10, 28.77, 81.84),
    "XGBoost + ROS":             (80.71, 41.34, 56.60, 47.78, 81.80),
}
REPORT_THRESHOLD = 0.45
REPORT_VALIDATION_F1 = 48.39
REPORT_FINAL = (78.50, 38.50, 63.52, 47.94, 81.75)          # accuracy, precision, recall, F1, ROC-AUC
REPORT_FINAL_CM = {"tn": 46333, "fp": 10684, "fn": 3841, "tp": 6688}
REPORT_COUNTS = {"rows": 225152, "no_diabetes": 190055, "diabetes": 35097, "duplicates_removed": 23897,
                 "conflicting_groups": 1536, "train": 157606, "test": 67546,
                 "train_no": 133038, "train_yes": 24568, "test_no": 57017, "test_yes": 10529,
                 "ros_diabetes": 66519, "ros_total": 199557, "inner_train": 126084, "inner_val": 31522}
METRIC_NAMES = ("Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC")
