"""Reusable statistical functions for the analysis notebook."""
import numpy as np
import pandas as pd
from scipy import stats


def describe(series):
    """Descriptive statistics for a numeric series (sample std, ddof=1)."""
    x = pd.Series(series).dropna()
    modes = x.mode()
    return pd.Series({
        "n": len(x), "mean": x.mean(), "median": x.median(),
        "mode": modes.iloc[0] if len(modes) <= 3 else np.nan,
        "std": x.std(), "variance": x.var(), "min": x.min(),
        "q1": x.quantile(.25), "q3": x.quantile(.75), "max": x.max(),
        "iqr": x.quantile(.75) - x.quantile(.25),
        "cv_%": 100 * x.std() / x.mean(),
        "skew": x.skew(), "excess_kurtosis": x.kurt(),
    })


def mean_ci(x, conf=0.95):
    """t-based confidence interval: returns (mean, margin_of_error, low, high)."""
    x = np.asarray(x, float)
    m = x.mean()
    moe = stats.t.ppf((1 + conf) / 2, len(x) - 1) * stats.sem(x)
    return m, moe, m - moe, m + moe


def proportion_ci(successes, n, conf=0.95):
    """Wilson score interval: returns (proportion, low, high)."""
    z = stats.norm.ppf((1 + conf) / 2)
    p = successes / n
    d = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / d
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / d
    return p, centre - half, centre + half


def welch(a, b):
    """Welch t-test with Cohen's d and a 95% CI for mean(a) - mean(b)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    r = stats.ttest_ind(a, b, equal_var=False)
    ci = r.confidence_interval()
    pooled = np.sqrt(((len(a)-1)*a.var(ddof=1) + (len(b)-1)*b.var(ddof=1)) / (len(a)+len(b)-2))
    return {"t": r.statistic, "df": r.df, "p": r.pvalue,
            "diff": a.mean() - b.mean(), "ci_low": ci.low, "ci_high": ci.high,
            "cohens_d": (a.mean() - b.mean()) / pooled,
            "p_mannwhitney": stats.mannwhitneyu(a, b).pvalue}


def anova(groups):
    """One-way ANOVA with eta squared and a Kruskal-Wallis robustness check."""
    groups = [np.asarray(g, float) for g in groups]
    f, p = stats.f_oneway(*groups)
    allv = np.concatenate(groups)
    between = sum(len(g) * (g.mean() - allv.mean())**2 for g in groups)
    return {"F": f, "p": p, "df1": len(groups) - 1, "df2": len(allv) - len(groups),
            "eta_sq": between / ((allv - allv.mean())**2).sum(),
            "p_kruskal": stats.kruskal(*groups).pvalue,
            "p_levene": stats.levene(*groups).pvalue}


def chi_square(a, b):
    """Chi-square test of independence with Cramer's V."""
    table = pd.crosstab(a, b)
    chi2, p, dof, expected = stats.chi2_contingency(table, correction=False)
    v = np.sqrt(chi2 / (table.values.sum() * (min(table.shape) - 1)))
    return {"chi2": chi2, "df": dof, "p": p, "cramers_v": v,
            "min_expected": expected.min()}


def holm(pvalues):
    """Holm-Bonferroni adjusted p-values (controls family-wise error)."""
    p = np.asarray(pvalues, float)
    order = np.argsort(p)
    adj = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order])
    out = np.empty_like(p)
    out[order] = np.minimum(adj, 1)
    return out


def ols(X, y):
    """Ordinary least squares with intercept. X is a DataFrame."""
    A = np.column_stack([np.ones(len(X)), X.values.astype(float)])
    y = np.asarray(y, float)
    beta = np.linalg.lstsq(A, y, rcond=None)[0]
    fitted = A @ beta
    resid = y - fitted
    n, k = A.shape
    sse, sst = resid @ resid, ((y - y.mean())**2).sum()
    se = np.sqrt(np.diag(np.linalg.inv(A.T @ A)) * sse / (n - k))
    crit = stats.t.ppf(.975, n - k)
    table = pd.DataFrame({"coef": beta, "std_err": se, "t": beta / se,
                          "p": 2 * stats.t.sf(np.abs(beta / se), n - k),
                          "ci_low": beta - crit*se, "ci_high": beta + crit*se},
                         index=["Intercept", *X.columns])
    r2 = 1 - sse / sst
    with np.errstate(divide="ignore"):
        f = (r2 / (k - 1)) / ((1 - r2) / (n - k))
    return {"table": table, "r2": r2, "adj_r2": 1 - (1 - r2)*(n - 1)/(n - k),
            "rmse": np.sqrt(sse / n), "F": f, "p_F": stats.f.sf(f, k - 1, n - k),
            "fitted": fitted, "resid": resid}


def logistic(X, y, iterations=50):
    """Logistic regression by Newton-Raphson, with odds ratios and Wald p-values."""
    A = np.column_stack([np.ones(len(X)), X.values.astype(float)])
    y = np.asarray(y, float)
    beta = np.zeros(A.shape[1])
    for _ in range(iterations):
        mu = 1 / (1 + np.exp(-A @ beta))
        hessian = A.T @ (A * (mu * (1 - mu))[:, None])
        step = np.linalg.solve(hessian, A.T @ (y - mu))
        beta += step
        if np.abs(step).max() < 1e-10:
            break
    else:
        raise RuntimeError("logistic regression did not converge")
    mu = 1 / (1 + np.exp(-A @ beta))
    se = np.sqrt(np.diag(np.linalg.inv(A.T @ (A * (mu*(1-mu))[:, None]))))
    table = pd.DataFrame({"odds_ratio": np.exp(beta), "or_low": np.exp(beta - 1.96*se),
                          "or_high": np.exp(beta + 1.96*se),
                          "p": 2 * stats.norm.sf(np.abs(beta / se))},
                         index=["Intercept", *X.columns])
    return {"table": table, "prob": mu}
