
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
"===== PREDICTIONS AND ACCURACY OF THE MODEL ======="
threshold = 0.5
train_preds,f = Prediction(w, b, X_train, threshold)
cv_preds,f_c = Prediction(w, b, X_cv, threshold)
test_preds,f_t = Prediction(w, b, X_test, threshold)

print(f)

train_acc = Accuracy(Y_train, train_preds)
cv_acc = Accuracy(Y_cv, cv_preds)
test_acc = Accuracy(Y_test, test_preds)

print("------------------------------------------------------------")
print(f"Train Accuracy : {train_acc:.2f}%")
print(f"CV Accuracy    : {cv_acc:.2f}%")
print(f"Test Accuracy  : {test_acc:.2f}%")

# Visualise_Cost_LP(J_cost, Num)
