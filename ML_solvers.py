import numpy as np

def fisher_scoring(X, y, w, family, tol=1e-8, max_iter=100):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    w = np.asarray(w, dtype=float)

    beta = np.zeros(X.shape[1])
    beta[0] = np.log(np.average(y, weights=w))

    for i in range(max_iter):
        mu = np.exp(X @ beta)

        if family == "poisson":
            score = X.T @ (w * (y - mu))
            weights = w * mu
        elif family == "gamma":
            score = X.T @ (w * (y / mu - 1))
            weights = w

        information = X.T @ np.diag(weights) @ X
        step = np.linalg.solve(information, score)
        beta = beta + step

        if np.max(np.abs(step)) < tol:
            return beta

    raise RuntimeError("Fisher scoring did not converge.")

def newton_raphson(X, y, w, family, tol=1e-8, max_iter=100):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    w = np.asarray(w, dtype=float)

    beta = np.zeros(X.shape[1])
    beta[0] = np.log(np.average(y, weights=w))

    for i in range(max_iter):
        mu = np.exp(X @ beta)

        if family == "poisson":
            score = X.T @ (w * (y - mu))
            weights = w * mu
        elif family == "gamma":
            score = X.T @ (w * (y / mu - 1))
            weights = w * y / mu

        negative_hessian = X.T @ np.diag(weights) @ X
        step = np.linalg.solve(negative_hessian, score)
        beta = beta + step

        if np.max(np.abs(step)) < tol:
            return beta

    raise RuntimeError("Newton–Raphson did not converge.")