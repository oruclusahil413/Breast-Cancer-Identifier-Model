import numpy as np
from Gradient import Gradient_Descend
from Cost import cost_function

def ChooseLambda(X,Y,num_of_iterations,alpha):

    print(" ===LAMBDA CHOOSING=== ")

    coarse_lambdas = [0.0, 0.001, 0.01, 0.1, 1.0, 10.0]
    cv_cost=0
    best_coarse_lambda=coarse_lambdas[1]

    for lam in coarse_lambdas:

        w_in=np.zeros(X.shape[0])
        b_in=0
        w_gt,b_gt,_,_=Gradient_Descend(
                                        w_in,b_in,X,Y,
                                       num_of_iterations,alpha,lam
        )
        best_cv_cost=cost_function(w_gt,b_gt,X,Y,lam=0)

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
        w_init = np.zeros(X.shape[1])
        b_init = 0.0

        w_tmp, b_tmp, _, _ = Gradient_Descend(
            w_init, b_init, X, Y, num_of_iterations, alpha, lam
        )
        cv_cost = cost_function(w_tmp, b_tmp, X, Y, reg_lambda=0.0)

        if cv_cost < best_cv_cost:
            best_cv_cost = cv_cost
            best_fine_lambda = float(lam)

    return round(best_fine_lambda, 5), round(float(best_cv_cost), 5)