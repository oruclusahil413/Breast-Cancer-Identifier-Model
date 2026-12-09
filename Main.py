from API_connect import save_model_state
"-------------------------------------------------------------------"

import numpy as np
from SKLearn import (
    X_train,
    X_cv,
    X_test,
    Y_train,
    Y_cv,
    Y_test,
    SaveDividedCsv,
)
from Model_Visualisation import (
    Visualise_Cost_LP,
    Visualise_Learning_Rate)

from Cost import (sigmoid, cost_function,
                  Prediction, Accuracy)
from Gradient import Gradient, Gradient_Descend
from Reg_Lambda_Threshold import ChooseLambda
from Comparison_Visualisation import PairComparisoVisualisation,LambdaVisualisation
from F1_Precision_Recall import Threshold_values
from API_connect import predict_one


SaveDividedCsv(X_train, Y_train, X_cv, Y_cv, X_test, Y_test)

num_of_iterations = 1000

"===== DATA VISUALISATION ======="
Data=PairComparisoVisualisation()
# print(Data)
# 1.
"===== FINDING OPTIMAL ALPHA LEARNING RATE ====="

best_alpha = Visualise_Learning_Rate(
    X_train, Y_train, num_of_iterations, reg_lambda=0.0
)
print(f"Best Alpha: {best_alpha}")
print("------------------------------------------------------------")


# 2.
" ==== FINDING OPTIMAL REGULATION-LAMBDA ======"
reg_lambda, best_cv_cost,J,Number,coarse_lambdas= ChooseLambda(
    X_train, Y_train, X_cv, Y_cv, num_of_iterations, best_alpha
)
LambdaVisualisation=LambdaVisualisation(J,Number,coarse_lambdas)
print(LambdaVisualisation)
# print(J)

print(f"Best Lambda: {reg_lambda} | CV Cost: {best_cv_cost}")
print("------------------------------------------------------------")


# 3.
"====== TRAINING AND TESTING ======"

w = np.zeros(X_train.shape[1])
b = 0.0

w, b, J_cost, Num = Gradient_Descend(
    w, b, X_train, Y_train, num_of_iterations, best_alpha, reg_lambda
)

print(f"W  :  {w}")
print("------------------------------------------------------------")
print(f"b  :  {b}")


# 4.
# 4.
"===== THRESHOLD TUNING & FINAL EVALUATION ======="
_, f_train = Prediction(w, b, X_train, 0.5)
_, f_cv = Prediction(w, b, X_cv, 0.5)
_, f_test = Prediction(w, b, X_test, 0.5)

best_threshold, Precision, Recall, F1 = Threshold_values(f_cv, Y_cv)
print(f"Best Threshold : {best_threshold}")
print(f"CV Precision   : {Precision}% | CV Recall: {Recall}% | CV F1: {F1}%")

train_preds, _ = Prediction(w, b, X_train, best_threshold)
cv_preds, _ = Prediction(w, b, X_cv, best_threshold)
test_preds, _ = Prediction(w, b, X_test, best_threshold)

train_acc = Accuracy(Y_train, train_preds)
cv_acc = Accuracy(Y_cv, cv_preds)
test_acc = Accuracy(Y_test, test_preds)

print("------------------------------------------------------------")
print(f"Train Accuracy : {train_acc:.2f}%")
print(f"CV Accuracy    : {cv_acc:.2f}%")
print(f"Test Accuracy  : {test_acc:.2f}%")
# Visualise_Cost_LP(J_cost, Num)

model_metrics = {
    "accuracy": round(test_acc, 2),
    "precision": Precision,
    "recall": Recall,
    "f1_score": F1,
}

model_metrics = {
    "accuracy": round(test_acc, 2),
    "precision": Precision,
    "recall": Recall,
    "f1_score": F1,
}

save_model_state(w, b, best_threshold, model_metrics)
print("Model parameters saved to model_state.json")

