from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Callable, Literal
import warnings
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.linalg import splu, spsolve
from scipy.stats import norm

OptionType = Literal["call", "put"]
MethodName = Literal["implicit", "crank-nicolson", "rannacher", "explicit"]
SolverName = Literal["splu", "spsolve", "thomas"]

@dataclass(frozen=True)
class MarketParams:
    S0: float = 100.0
    K: float = 100.0
    T: float = 1.0
    r: float = 0.10
    sigma: float = 0.20
    q: float = 0.0

    def validate(self) -> None:
        if self.S0 <= 0 or self.K <= 0:
            raise ValueError("S0 and K must be positive.")
        if self.T <= 0:
            raise ValueError("T must be positive.")
        if self.sigma <= 0:
            raise ValueError("sigma must be positive.")

@dataclass(frozen=True)
class GridSpec:
    space_intervals: int = 400 
    time_intervals: int = 400  
    domain_factor: float = 3.0

    def validate(self) -> None:
        if self.space_intervals < 4 or self.time_intervals < 1:
            raise ValueError("Use space_intervals >= 4 and time_intervals >= 1.")
        if self.domain_factor <= 1:
            raise ValueError("domain_factor must exceed 1.")


@dataclass
class FDMResult:
    S: np.ndarray
    tau: np.ndarray
    values: np.ndarray  
    price: float
    runtime: float
    dx: float
    dt: float
    method: str
    solver: str
    explicit_diffusion_number: float


class ThomasFactor:
    def __init__(self, lower: np.ndarray, diag: np.ndarray, upper: np.ndarray):
        lower = np.asarray(lower, dtype=float)
        diag = np.asarray(diag, dtype=float)
        upper = np.asarray(upper, dtype=float)
        n = diag.size
        if lower.size != n - 1 or upper.size != n - 1:
            raise ValueError("Invalid tridiagonal dimensions")
        self.n = n
        self.lower = lower.copy()
        self.den = np.empty(n, dtype=float)
        self.cprime = np.empty(max(n - 1, 0), dtype=float)
        self.den[0] = diag[0]
        if abs(self.den[0]) < 1e-15:
            raise np.linalg.LinAlgError("Zero pivot in Thomas factorization")
        if n > 1:
            self.cprime[0] = upper[0] / self.den[0]
        for i in range(1, n):
            self.den[i] = diag[i] - lower[i - 1] * self.cprime[i - 1]
            if abs(self.den[i]) < 1e-15:
                raise np.linalg.LinAlgError("Zero pivot in Thomas factorization")
            if i < n - 1:
                self.cprime[i] = upper[i] / self.den[i]
    def solve(self, rhs: np.ndarray) -> np.ndarray:
        rhs = np.asarray(rhs, dtype=float)
        if rhs.shape != (self.n,):
            raise ValueError("RHS has an invalid shape")
        dprime = np.empty(self.n, dtype=float)
        dprime[0] = rhs[0] / self.den[0]
        for i in range(1, self.n):
            dprime[i] = (rhs[i] - self.lower[i - 1] * dprime[i - 1]) / self.den[i]
        x = np.empty(self.n, dtype=float)
        x[-1] = dprime[-1]
        for i in range(self.n - 2, -1, -1):
            x[i] = dprime[i] - self.cprime[i] * x[i + 1]
        return x

def black_scholes_price(
    S: np.ndarray | float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    q: float = 0.0,
    option: OptionType = "call",
) -> np.ndarray | float:
    S_arr = np.asarray(S, dtype=float)
    if T <= 0:
        payoff = np.maximum(S_arr - K, 0.0) if option == "call" else np.maximum(K - S_arr, 0.0)
        return float(payoff) if np.ndim(S) == 0 else payoff
    sqrtT = np.sqrt(T)
    d1 = (np.log(S_arr / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * sqrtT)
    d2 = d1 - sigma * sqrtT
    if option == "call":
        val = S_arr * np.exp(-q * T) * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    elif option == "put":
        val = K * np.exp(-r * T) * norm.cdf(-d2) - S_arr * np.exp(-q * T) * norm.cdf(-d1)
    else:
        raise ValueError("option must be 'call' or 'put'")
    return float(val) if np.ndim(S) == 0 else val


def black_scholes_delta(
    S: np.ndarray | float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    q: float = 0.0,
    option: OptionType = "call",
) -> np.ndarray | float:
    S_arr = np.asarray(S, dtype=float)
    d1 = (np.log(S_arr / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    val = np.exp(-q * T) * norm.cdf(d1)
    if option == "put":
        val = val - np.exp(-q * T)
    return float(val) if np.ndim(S) == 0 else val

def black_scholes_gamma(
    S: np.ndarray | float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    q: float = 0.0,
) -> np.ndarray | float:
    S_arr = np.asarray(S, dtype=float)
    d1 = (np.log(S_arr / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    val = np.exp(-q * T) * norm.pdf(d1) / (S_arr * sigma * np.sqrt(T))
    return float(val) if np.ndim(S) == 0 else val

def payoff(S: np.ndarray, K: float, option: OptionType) -> np.ndarray:
    return np.maximum(S - K, 0.0) if option == "call" else np.maximum(K - S, 0.0)


def boundary_values(
    tau: float,
    S_min: float,
    S_max: float,
    p: MarketParams,
    option: OptionType,
) -> tuple[float, float]:
    if option == "call":
        left = max(S_min * np.exp(-p.q * tau) - p.K * np.exp(-p.r * tau), 0.0)
        right = max(S_max * np.exp(-p.q * tau) - p.K * np.exp(-p.r * tau), 0.0)
    else:
        left = max(p.K * np.exp(-p.r * tau) - S_min * np.exp(-p.q * tau), 0.0)
        right = max(p.K * np.exp(-p.r * tau) - S_max * np.exp(-p.q * tau), 0.0)
    return left, right


def _space_operator(M: int, dx: float, p: MarketParams) -> tuple[float, float, float, sparse.csc_matrix]:
    mu = p.r - p.q - 0.5 * p.sigma**2
    lower = 0.5 * p.sigma**2 / dx**2 - mu / (2.0 * dx)
    diag = -p.sigma**2 / dx**2 - p.r
    upper = 0.5 * p.sigma**2 / dx**2 + mu / (2.0 * dx)
    n = M - 1
    L = sparse.diags(
        [np.full(n - 1, lower), np.full(n, diag), np.full(n - 1, upper)],
        offsets=[-1, 0, 1],
        shape=(n, n),
        format="csc",
    )
    return lower, diag, upper, L


def _make_solver(A: sparse.csc_matrix, solver: SolverName) -> Callable[[np.ndarray], np.ndarray]:
    if solver == "splu":
        lu = splu(A)
        return lu.solve
    if solver == "spsolve":
        return lambda rhs: np.asarray(spsolve(A, rhs), dtype=float)
    if solver == "thomas":
        lower = A.diagonal(-1)
        diag = A.diagonal(0)
        upper = A.diagonal(1)
        factor = ThomasFactor(lower, diag, upper)
        return factor.solve
    raise ValueError(f"Unknown solver: {solver}")


def solve_fdm(
    p: MarketParams,
    grid: GridSpec,
    method: MethodName = "implicit",
    solver: SolverName = "splu",
    option: OptionType = "call",
    store_surface: bool = True,
) -> FDMResult:
    p.validate()
    grid.validate()
    if method not in {"implicit", "crank-nicolson", "rannacher", "explicit"}:
        raise ValueError("Invalid method.")
    if method == "explicit" and solver != "splu":
        solver = "splu"

    S_min = p.K / grid.domain_factor
    S_max = p.K * grid.domain_factor
    x = np.linspace(np.log(S_min), np.log(S_max), grid.space_intervals + 1)
    S = np.exp(x)
    dx = x[1] - x[0]
    dt = p.T / grid.time_intervals
    tau = np.linspace(0.0, p.T, grid.time_intervals + 1)

    lower, _, upper, L = _space_operator(grid.space_intervals, dx, p)
    nint = grid.space_intervals - 1
    I = sparse.eye(nint, format="csc")

    values = np.empty((grid.time_intervals + 1, grid.space_intervals + 1), dtype=float) if store_surface else np.empty((2, grid.space_intervals + 1), dtype=float)
    u = payoff(S, p.K, option)
    if store_surface:
        values[0] = u
    else:
        values[0] = u

    diffusion_number = p.sigma**2 * dt / dx**2
    if method == "explicit" and diffusion_number > 1.0:
        warnings.warn(
            f"Explicit diffusion number is {diffusion_number:.3f}; instability is likely.",
            RuntimeWarning,
        )

    def gvec(tau_value: float) -> np.ndarray:
        left, right = boundary_values(tau_value, S_min, S_max, p, option)
        g = np.zeros(nint, dtype=float)
        g[0] = lower * left
        g[-1] = upper * right
        return g

    def force_boundaries(arr: np.ndarray, tau_value: float) -> None:
        arr[0], arr[-1] = boundary_values(tau_value, S_min, S_max, p, option)

    def step_theta(u_old: np.ndarray, t0: float, h: float, theta: float, solve: Callable[[np.ndarray], np.ndarray] | None) -> np.ndarray:
        A = I - theta * h * L
        B = I + (1.0 - theta) * h * L
        rhs = B @ u_old[1:-1] + h * ((1.0 - theta) * gvec(t0) + theta * gvec(t0 + h))
        interior = rhs if theta == 0.0 else solve(rhs)  # type: ignore[misc]
        u_new = np.empty_like(u_old)
        u_new[1:-1] = interior
        force_boundaries(u_new, t0 + h)
        return u_new

    start = perf_counter()

    if method == "rannacher":
        h = 0.5 * dt
        A_half = I - h * L
        solve_half = _make_solver(A_half, solver)
        u = step_theta(u, 0.0, h, 1.0, solve_half)
        u = step_theta(u, h, h, 1.0, solve_half)
        if store_surface:
            values[1] = u
        else:
            values[1] = u

        if grid.time_intervals > 1:
            A_cn = I - 0.5 * dt * L
            solve_cn = _make_solver(A_cn, solver)
            for n in range(1, grid.time_intervals):
                u = step_theta(u, tau[n], dt, 0.5, solve_cn)
                if store_surface:
                    values[n + 1] = u
                else:
                    values[(n + 1) % 2] = u
    else:
        theta = {"implicit": 1.0, "crank-nicolson": 0.5, "explicit": 0.0}[method]
        solve = None
        if theta > 0:
            A = I - theta * dt * L
            solve = _make_solver(A, solver)
        for n in range(grid.time_intervals):
            u = step_theta(u, tau[n], dt, theta, solve)
            if store_surface:
                values[n + 1] = u
            else:
                values[(n + 1) % 2] = u

    runtime = perf_counter() - start
    price = float(np.interp(p.S0, S, u))
    if not store_surface:
        values = np.vstack([payoff(S, p.K, option), u])
        tau = np.array([0.0, p.T])

    return FDMResult(
        S=S,
        tau=tau,
        values=values,
        price=price,
        runtime=runtime,
        dx=dx,
        dt=dt,
        method=method,
        solver=solver,
        explicit_diffusion_number=diffusion_number,
    )


def numerical_greeks(S: np.ndarray, V: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    delta = np.gradient(V, S, edge_order=2)
    gamma = np.gradient(delta, S, edge_order=2)
    return delta, gamma


def error_metrics(result: FDMResult, p: MarketParams, option: OptionType = "call", trim: float = 0.05) -> dict[str, float]:
    exact = black_scholes_price(result.S, p.K, p.T, p.r, p.sigma, p.q, option)
    err = np.abs(result.values[-1] - exact)
    lo = int(trim * result.S.size)
    hi = int((1.0 - trim) * result.S.size)
    sl = slice(max(lo, 1), min(hi, result.S.size - 1))
    point_exact = black_scholes_price(p.S0, p.K, p.T, p.r, p.sigma, p.q, option)
    return {
        "price": result.price,
        "point_abs_error": abs(result.price - point_exact),
        "linf_error_trimmed": float(np.max(err[sl])),
        "l2_error_trimmed": float(np.sqrt(np.mean(err[sl] ** 2))),
        "runtime_seconds": result.runtime,
        "dx": result.dx,
        "dt": result.dt,
    }


def eoc(errors: np.ndarray, hs: np.ndarray) -> np.ndarray:
    out = np.full(errors.size, np.nan)
    for i in range(1, errors.size):
        out[i] = np.log(errors[i - 1] / errors[i]) / np.log(hs[i - 1] / hs[i])
    return out


def convergence_study(
    p: MarketParams,
    Ms: list[int],
    methods: list[MethodName],
    domain_factor: float = 3.0,
    solver: SolverName = "splu",
) -> pd.DataFrame:
    rows: list[dict[str, float | int | str]] = []
    for method in methods:
        for M in Ms:
            grid = GridSpec(space_intervals=M, time_intervals=M, domain_factor=domain_factor)
            result = solve_fdm(p, grid, method=method, solver=solver, store_surface=False)
            metrics = error_metrics(result, p)
            rows.append({"method": method, "M": M, "N": M, **metrics})
    df = pd.DataFrame(rows)
    for method in methods:
        idx = df["method"] == method
        sub = df.loc[idx].sort_values("M")
        df.loc[sub.index, "EOC_point"] = eoc(sub["point_abs_error"].to_numpy(), sub["dx"].to_numpy())
        df.loc[sub.index, "EOC_Linf"] = eoc(sub["linf_error_trimmed"].to_numpy(), sub["dx"].to_numpy())
    return df.sort_values(["method", "M"]).reset_index(drop=True)


def solver_benchmark(
    p: MarketParams,
    Ms: list[int],
    repetitions: int = 3,
    domain_factor: float = 3.0,
) -> pd.DataFrame:
    rows = []
    exact = black_scholes_price(p.S0, p.K, p.T, p.r, p.sigma, p.q, "call")
    for M in Ms:
        N = M
        for solver in ("splu", "thomas", "spsolve"):
            times = []
            prices = []
            for _ in range(repetitions):
                res = solve_fdm(
                    p,
                    GridSpec(space_intervals=M, time_intervals=N, domain_factor=domain_factor),
                    method="implicit",
                    solver=solver,  # type: ignore[arg-type]
                    store_surface=False,
                )
                times.append(res.runtime)
                prices.append(res.price)
            rows.append(
                {
                    "solver": solver,
                    "M": M,
                    "N": N,
                    "median_runtime_seconds": float(np.median(times)),
                    "price": float(np.mean(prices)),
                    "abs_error": float(abs(np.mean(prices) - exact)),
                }
            )
    return pd.DataFrame(rows)


def sparse_memory_table(sizes: list[int]) -> pd.DataFrame:
    rows = []
    for m in sizes:
        nnz = 3 * m - 2
        dense_bytes = 8 * m * m
        csc_bytes = 8 * nnz + 4 * nnz + 4 * (m + 1)
        rows.append(
            {
                "matrix_size": m,
                "nnz": nnz,
                "density_percent": 100.0 * nnz / (m * m),
                "dense_MB": dense_bytes / 1024**2,
                "approx_CSC_MB": csc_bytes / 1024**2,
            }
        )
    return pd.DataFrame(rows)


def make_test_cases() -> pd.DataFrame:
    return pd.DataFrame(
        [
            ["baseline_ATM", 100, 100, 1.00, 0.10, 0.20, 0.00],
            ["short_maturity", 100, 100, 0.10, 0.05, 0.20, 0.00],
            ["long_maturity", 100, 100, 3.00, 0.05, 0.20, 0.00],
            ["low_volatility", 100, 100, 1.00, 0.05, 0.10, 0.00],
            ["high_volatility", 100, 100, 1.00, 0.05, 0.60, 0.00],
            ["deep_ITM_call", 150, 100, 1.00, 0.05, 0.25, 0.00],
            ["deep_OTM_call", 60, 100, 1.00, 0.05, 0.25, 0.00],
            ["dividend_yield", 100, 100, 1.00, 0.05, 0.25, 0.03],
        ],
        columns=["case", "S0", "K", "T", "r", "sigma", "q"],
    )


def _savefig(path_base: Path) -> None:
    plt.tight_layout()
    plt.savefig(path_base.with_suffix(".png"), dpi=220, bbox_inches="tight")
    plt.close()


def generate_outputs(output_dir: str | Path) -> None:
    output_dir = Path(output_dir)
    figures = output_dir / "figures"
    results_dir = output_dir / "results"
    figures.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    p = MarketParams()
    exact0 = black_scholes_price(p.S0, p.K, p.T, p.r, p.sigma, p.q, "call")

    methods: list[MethodName] = ["implicit", "crank-nicolson", "rannacher",]
    baseline_rows = []
    baseline_results: dict[str, FDMResult] = {}
    for method in methods:
        res = solve_fdm(p, GridSpec(space_intervals=500, time_intervals=500, domain_factor=3.0), method=method, solver="splu", store_surface=True)
        baseline_results[method] = res
        m = error_metrics(res, p)
        baseline_rows.append({"method": method, "analytic_price": exact0, **m})
    baseline_df = pd.DataFrame(baseline_rows)
    baseline_df.to_csv(results_dir / "baseline_comparison.csv", index=False)

    # Price curves
    plt.figure(figsize=(8, 5))
    S_plot = baseline_results["implicit"].S
    exact_curve = black_scholes_price(S_plot, p.K, p.T, p.r, p.sigma, p.q, "call")
    plt.plot(S_plot, exact_curve, linewidth=2.2, label="Analytic Black-Scholes")
    for method in methods:
        plt.plot(S_plot, baseline_results[method].values[-1], linewidth=1.4, label=method)
    plt.xlim(50, 160)
    plt.ylim(-1, 75)
    plt.xlabel("Underlying price S")
    plt.ylabel("European call value")
    plt.title("Finite-difference prices versus the analytic solution")
    plt.grid(alpha=0.25)
    plt.legend()
    _savefig(figures / "price_comparison")

    # Absolute-error curves
    plt.figure(figsize=(8, 5))
    for method in methods:
        err = np.abs(baseline_results[method].values[-1] - exact_curve)
        plt.semilogy(S_plot, np.maximum(err, 1e-14), linewidth=1.5, label=method)
    plt.xlim(50, 160)
    plt.xlabel("Underlying price S")
    plt.ylabel("Absolute error")
    plt.title("Pointwise absolute pricing error")
    plt.grid(alpha=0.25)
    plt.legend()
    _savefig(figures / "absolute_error")

    # Convergence
    conv = convergence_study(p, [50, 100, 200, 400, 800], methods)
    conv.to_csv(results_dir / "convergence_results.csv", index=False)
    plt.figure(figsize=(8, 5))
    for method in methods:
        sub = conv[conv.method == method]
        plt.loglog(sub.M, sub.point_abs_error, marker="o", label=method)
    plt.xlabel("Number of space intervals M (N=M)")
    plt.ylabel("Absolute error at S0")
    plt.title("Grid-refinement convergence")
    plt.grid(alpha=0.25, which="both")
    plt.legend()
    _savefig(figures / "convergence")

    # Solver runtime benchmark
    bench = solver_benchmark(p, [100, 200, 400, 800], repetitions=3)
    bench.to_csv(results_dir / "solver_benchmark.csv", index=False)
    plt.figure(figsize=(8, 5))
    for solver in ("splu", "thomas", "spsolve"):
        sub = bench[bench.solver == solver]
        plt.loglog(sub.M, sub.median_runtime_seconds, marker="o", label=solver)
    plt.xlabel("M=N")
    plt.ylabel("Median runtime (seconds)")
    plt.title("Repeated tridiagonal solves: runtime comparison")
    plt.grid(alpha=0.25, which="both")
    plt.legend()
    _savefig(figures / "solver_runtime")

    # Price surface from Rannacher-CN
    surf = solve_fdm(p, GridSpec(space_intervals=180, time_intervals=120, domain_factor=3.0), method="rannacher", solver="splu", store_surface=True)
    S_mask = (surf.S >= 40) & (surf.S <= 180)
    S_s = surf.S[S_mask]
    T_s = surf.tau
    SS, TT = np.meshgrid(S_s, T_s)
    VV = surf.values[:, S_mask]
    fig = plt.figure(figsize=(9, 6))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot_surface(SS, TT, VV, cmap="viridis", linewidth=0, antialiased=True)
    ax.set_xlabel("S")
    ax.set_ylabel("Time to maturity tau")
    ax.set_zlabel("Option value")
    ax.set_title("European call solution surface (Rannacher-CN)")
    plt.tight_layout()
    plt.savefig((figures / "solution_surface").with_suffix(".png"), dpi=220, bbox_inches="tight")
    plt.close()

    # Greeks
    rann = baseline_results["rannacher"]
    delta_num, gamma_num = numerical_greeks(rann.S, rann.values[-1])
    delta_exact = black_scholes_delta(rann.S, p.K, p.T, p.r, p.sigma, p.q, "call")
    gamma_exact = black_scholes_gamma(rann.S, p.K, p.T, p.r, p.sigma, p.q)

    plt.figure(figsize=(8, 5))
    plt.plot(rann.S, delta_exact, linewidth=2.0, label="analytic Delta")
    plt.plot(rann.S, delta_num, linestyle="--", linewidth=1.5, label="numerical Delta")
    plt.xlim(60, 150)
    plt.xlabel("S")
    plt.ylabel("Delta")
    plt.title("Delta comparison")
    plt.grid(alpha=0.25)
    plt.legend()
    _savefig(figures / "delta_comparison")

    plt.figure(figsize=(8, 5))
    plt.plot(rann.S, gamma_exact, linewidth=2.0, label="analytic Gamma")
    plt.plot(rann.S, gamma_num, linestyle="--", linewidth=1.5, label="numerical Gamma")
    plt.xlim(60, 150)
    plt.xlabel("S")
    plt.ylabel("Gamma")
    plt.title("Gamma comparison")
    plt.grid(alpha=0.25)
    plt.legend()
    _savefig(figures / "gamma_comparison")

    # Explicit stability demonstration
    stable = solve_fdm(p, GridSpec(space_intervals=160, time_intervals=900, domain_factor=3.0), method="explicit", store_surface=False)
    unstable = solve_fdm(p, GridSpec(space_intervals=160, time_intervals=70, domain_factor=3.0), method="explicit", store_surface=False)
    exact_e = black_scholes_price(stable.S, p.K, p.T, p.r, p.sigma, p.q, "call")
    plt.figure(figsize=(8, 5))
    plt.plot(stable.S, exact_e, linewidth=2.0, label="analytic")
    plt.plot(stable.S, stable.values[-1], linewidth=1.5, label=f"explicit stable (lambda={stable.explicit_diffusion_number:.2f})")
    unstable_plot = np.clip(unstable.values[-1], -20, 80)
    plt.plot(unstable.S, unstable_plot, linestyle="--", linewidth=1.2,
             label=f"explicit unstable, clipped (lambda={unstable.explicit_diffusion_number:.2f})")
    plt.xlim(50, 160)
    plt.ylim(-20, 80)
    plt.xlabel("S")
    plt.ylabel("Call value")
    plt.title("Conditional stability of the explicit scheme")
    plt.grid(alpha=0.25)
    plt.legend(fontsize=8)
    _savefig(figures / "explicit_stability")

    # Test cases and validation results.
    cases = make_test_cases()
    cases.to_csv(results_dir / "test_cases.csv", index=False)
    validation_rows = []
    for row in cases.itertuples(index=False):
        pp = MarketParams(S0=row.S0, K=row.K, T=row.T, r=row.r, sigma=row.sigma, q=row.q)
        exact = black_scholes_price(pp.S0, pp.K, pp.T, pp.r, pp.sigma, pp.q, "call")
        res = solve_fdm(pp, GridSpec(space_intervals=500, time_intervals=500, domain_factor=4.0), method="rannacher", solver="splu", store_surface=False)
        validation_rows.append(
            {
                "case": row.case,
                "analytic_call": exact,
                "fdm_call": res.price,
                "abs_error": abs(res.price - exact),
                "runtime_seconds": res.runtime,
            }
        )
    pd.DataFrame(validation_rows).to_csv(results_dir / "test_case_results.csv", index=False)

    sparse_memory_table([99, 499, 999, 2998, 4998]).to_csv(results_dir / "sparse_memory.csv", index=False)
    
if __name__ == "__main__":
    output_folder = Path(__file__).resolve().parent / "outputs"
    generate_outputs(output_folder)
