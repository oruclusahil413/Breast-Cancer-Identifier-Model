import numpy as np
from Gradient import Gradient_Descend
from Cost import cost_function
from Comparison_Visualisation import LambdaVisualisation

def ChooseLambda(X_train, Y_train, X_cv, Y_cv,
                 num_of_iterations, alpha):
    print(" ===LAMBDA CHOOSING=== ")

    coarse_lambdas = [0.0, 0.001, 0.01, 0.1, 1.0, 10.0]
    best_cv_cost = float("inf")
    best_coarse_lambda = coarse_lambdas[0]

    J= []
    Number=[]

    for lam in coarse_lambdas:
        w_in = np.zeros(X_train.shape[1])
        b_in = 0.0

        w_gt, b_gt, J_cost, Num = Gradient_Descend(
            w_in, b_in, X_train, Y_train, num_of_iterations, alpha, lam
        )

        J.append(J_cost)
        Number.append(Num)

        cv_cost = cost_function(w_gt, b_gt, X_cv, Y_cv, reg_lambda=0.0)

        if cv_cost < best_cv_cost:
            best_cv_cost = cv_cost
            best_coarse_lambda = lam

    if best_coarse_lambda == 0.0:

        fine_lambdas = np.linspace(0.0, 0.005, 15)

    else:

        low = best_coarse_lambda * 0.2
        high = best_coarse_lambda * 3.0
        fine_lambdas = np.linspace(low, high, 15)

    best_fine_lambda = best_coarse_lambda

    for lam in fine_lambdas:

        w_init = np.zeros(X_train.shape[1])
        b_init = 0.0

        w_tmp, b_tmp, _, _ = Gradient_Descend(
            w_init, b_init, X_train, Y_train, num_of_iterations, alpha, lam
        )
        cv_cost = cost_function(w_tmp, b_tmp, X_cv, Y_cv, reg_lambda=0.0)

        if cv_cost < best_cv_cost:

            best_cv_cost = cv_cost
            best_fine_lambda = float(lam)

    return round(best_fine_lambda, 5), round(float(best_cv_cost), 5),J,Number,coarse_lambdas
