def find_best_lambda_coarse_to_fine(
    X_train, Y_train, X_cv, Y_cv, learning_rate, num_iterations
):
    """Find optimal L2 regularization lambda using two-stage Coarse-to-Fine search on CV set."""
    # Stage 1: Coarse search across orders of magnitude
    coarse_lambdas = [0.0, 0.001, 0.01, 0.1, 1.0, 10.0]
    best_coarse_lambda = 0.0
    best_cv_cost = float("inf")

    for lam in coarse_lambdas:
        w_init = np.zeros(X_train.shape[1])
        b_init = 0.0

        w_tmp, b_tmp, _, _ = gradient_descent(
            w_init, b_init, X_train, Y_train, num_iterations, learning_rate, lam
        )
        # Evaluate pure unregularized log-loss on Cross-Validation set
        cv_cost = cost_function(w_tmp, b_tmp, X_cv, Y_cv, reg_lambda=0.0)

        if cv_cost < best_cv_cost:
            best_cv_cost = cv_cost
            best_coarse_lambda = lam

    # Stage 2: Fine search zoomed around the winning coarse region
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

        w_tmp, b_tmp, _, _ = gradient_descent(
            w_init, b_init, X_train, Y_train, num_iterations, learning_rate, lam
        )
        cv_cost = cost_function(w_tmp, b_tmp, X_cv, Y_cv, reg_lambda=0.0)

        if cv_cost < best_cv_cost:
            best_cv_cost = cv_cost
            best_fine_lambda = float(lam)

    return round(best_fine_lambda, 5), round(float(best_cv_cost), 5)
