"""Stage 6: least-energy operating point per coker level (METHODOLOGY.md 6.3). At fixed blend w the decisions are T, P,
the hydrogen flow F and the recycle purity R (set by the purge). The objective is E_real, the simulated energy plus
the energy of the hydrogen the unit uses (hydrogen_energy_kw). The surrogate, the mean of five ReLU networks written
as one, enters through OMLT as a MILP solved by CPLEX on NEOS. Specifications are hard constraints on the prediction
(MICL) or on h(x) + q u(x) (C-MICL). Catalyst life (catalyst_life_years) enters as a floor or as the objective,
through secants of its logarithm.
"""

from __future__ import annotations

import contextlib
import itertools
import logging
import signal
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import onnx
import pandas as pd
import pyomo.environ as pe
from omlt import OmltBlock
from omlt.io import load_onnx_neural_network
from omlt.neuralnet import ReluBigMFormulation

from src.config import ProcessConfig

if TYPE_CHECKING:
    from src.data import ExtrapolationDomain

@dataclass(frozen=True)
class Specification:
    """Upper limits in native units, keyed by output column."""
    limits: dict[str, float]


@dataclass
class ConformalMargin:
    """C-MICL inputs of one network: the u(x) graph, its normalisation, the conformal quantile and the floor of the
    normalised score, one entry per constrained output.
    """
    onnx_path: str
    norm: np.ndarray
    q_hat: np.ndarray
    target_cols: list[str]
    floor: np.ndarray


@dataclass
class ProcessResponses:
    """Linear process responses (src.models.LinearResponse) fitted in Cell 6; reactor_outlet_temp_c is required because
    it carries the limit. t_out_margin is added before the limit.
    """
    models: dict[str, Any]
    t_out_limit: float
    t_out_margin: float = 0.0


@dataclass
class SolveResult:
    """Outcome of one NEOS job: status optimal, infeasible or error, and the solution point when optimal."""

    status: str
    termination: str
    solve_seconds: float
    point: dict[str, float] = field(default_factory=dict)
    message: str = ""


def feed_flow_m3_h(w: float, config: ProcessConfig) -> float:
    """V(w) = V_SR / (1 - w/100): the straight-run flow is fixed and the coker flow is added."""
    return config.sr_flow_baseline_m3_h / (1.0 - w / 100.0)


def decision_bounds(w: float, config: ProcessConfig) -> dict[str, tuple[float, float]]:
    """Bounds of the decisions at blend w, in input_cols order after w: the sampled ranges, F from the H2/HC range at
    this blend.
    """
    v = feed_flow_m3_h(w, config)
    lo, hi = config.design_ratio_bounds
    return {
        "inlet_temp_c": config.phys_temp_bounds,
        "reactor_pressure_kpa": config.phys_pressure_bounds,
        "h2_flow_kgmole_h": (lo * v / config.molar_to_stdm3, hi * v / config.molar_to_stdm3),
        "recycle_h2_purity_tee": config.design_purity_bounds,
    }


DECISIONS = ("inlet_temp_c", "reactor_pressure_kpa", "h2_flow_kgmole_h", "recycle_h2_purity_tee")


def box_corners(w: float, bounds: dict[str, tuple[float, float]]) -> np.ndarray:
    """Every corner of the decision box at blend w, as full input rows."""
    return np.array([[w, *c] for c in itertools.product(*(bounds[d] for d in DECISIONS))])


def hydrogen_energy_kw(make_up_kmol_h: Any, loss_kmol_h: Any, config: ProcessConfig) -> Any:
    """Energy equivalent of the hydrogen used by the unit, kW: make-up hydrogen at its production energy minus the
    hydrogen sent to fuel gas at its lower heating value.
    """
    return (make_up_kmol_h * config.hydrogen_production_energy_kj_per_kmol
            - loss_kmol_h * config.hydrogen_lhv_kj_per_kmol) / 3600.0


def catalyst_life_years(headroom_c: Any, p_kpa: Any, purity: Any, config: ProcessConfig) -> Any:
    """Catalyst cycle length, years: the design life scaled by the start-of-run headroom to the end-of-run limit (T_lim
    - T_out) over the temperature rise of a cycle, and by the H2 partial pressure P R to a power.
    """
    return (config.catalyst_design_life_years * headroom_c / config.cycle_temperature_rise_c
            * (p_kpa * purity / config.design_h2_partial_pressure_kpa) ** config.life_h2_pressure_exponent)


def log_secants(lo: float, hi: float, step: float = 1.1) -> list[tuple[float, float]]:
    """Secants of ln z on breakpoints at most 10 % apart over [lo, hi], as (slope, intercept). ln is concave, so s <=
    every secant keeps s <= ln z, at most 0.12 % short in z, and needs no binary variable.
    """
    z = np.geomspace(lo, hi, max(1, int(np.ceil(np.log(hi / lo) / np.log(step)))) + 1)
    slope = np.diff(np.log(z)) / np.diff(z)
    return list(zip(slope, np.log(z[:-1]) - slope * z[:-1]))


def _linear_expression(response: Any, w: float, decisions: list[Any]) -> Any:
    """The fitted linear response at blend w as an expression in the decisions (same terms as operating_features)."""
    c = response.coef
    center = np.asarray(response.center, dtype=float)
    dw, n = w - center[0], len(decisions)
    return c[0] + c[1] * dw + c[2] * dw**2 + sum(
        (c[3 + j] + c[3 + n + j] * dw) * (d - center[1 + j]) for j, d in enumerate(decisions))


def least_over_box(response: Any, w: float, config: ProcessConfig) -> float:
    """Least value of a linear response over the decision box at blend w: linear in the decisions, so it lies at a
    corner. A blend whose least T_out exceeds the limit has no feasible point whatever the specifications.
    """
    corners = box_corners(w, decision_bounds(w, config))
    return float(min(_linear_expression(response, w, list(c[1:])) for c in corners))


@dataclass(frozen=True)
class DataRegion:
    """Convex hull of the development inputs offset outward by delta: facets A u + b <= delta on unit-scaled inputs,
    linear in the decisions at fixed w, so no binary variable. delta = 0 confines the optimum to the hull.
    """
    normals: np.ndarray
    offsets: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    delta: float = 0.0

    @classmethod
    def from_domain(cls, domain: ExtrapolationDomain, delta: float) -> DataRegion:
        """The hull facets of a fitted ExtrapolationDomain, offset by delta."""
        return cls(np.asarray(domain.facet_normals), np.asarray(domain.facet_offsets),
                   np.asarray(domain.lower), np.asarray(domain.upper), float(delta))


def _network_definition(onnx_path: str, scaled_bounds: list[tuple[float, float]]) -> Any:
    """Input bounds in scaled units set the big-M constants."""
    graph = onnx.load(onnx_path)
    probe = load_onnx_neural_network(graph)
    layer_idx = list(next(iter(probe.input_layers)).output_indexes)
    bounds = {}
    for i, b in enumerate(scaled_bounds):
        bounds[i] = b
        if i < len(layer_idx):
            bounds[layer_idx[i]] = b
    return load_onnx_neural_network(graph, input_bounds=bounds)


def _attach_network(model: pe.ConcreteModel, name: str, onnx_path: str,
                    scaled_bounds: list[tuple[float, float]]) -> OmltBlock:
    """Add the network in onnx_path as a big-M OMLT block whose inputs are model.x_scaled."""
    block = OmltBlock()
    model.add_component(name, block)
    net = _network_definition(onnx_path, scaled_bounds)
    # OMLT initialises its inputs at 0, outside the fixed coker bound; only that Pyomo warning (W1002) is silenced.
    pyomo_core = logging.getLogger("pyomo.core")
    level = pyomo_core.level
    pyomo_core.setLevel(logging.ERROR)
    try:
        block.build_formulation(ReluBigMFormulation(net))
    finally:
        pyomo_core.setLevel(level)
    for i, key in enumerate(block.inputs.keys()):
        model.add_component(f"{name}_input_{i}", pe.Constraint(expr=block.inputs[key] == model.x_scaled[i]))
    return block


def build_operating_point_model(
    w: float, onnx_path: str, scaling: dict[str, Any], config: ProcessConfig,
    spec: Specification, margin: ConformalMargin | None = None, objective: str = "e_real_kw",
    responses: ProcessResponses | None = None, make_up_cap: float | None = None, augmecon_delta: float = 0.0,
    eps_range: float = 1.0, goal_programme: bool = False,
    region: DataRegion | None = None, deviation_cap: float | None = None, life_floor: float | None = None,
) -> pe.ConcreteModel:
    """min objective(w, T, P, F, R) subject to the decision bounds and the specifications. objective is a network output
    or a process response. margin=None gives MICL, a ConformalMargin gives C-MICL with u(x) as a second OMLT block.
    responses adds the process responses and the outlet-temperature limit; make_up_cap is the epsilon constraint;
    region adds the offset hull.
    """
    xm, xs = np.asarray(scaling["x_mean"]), np.asarray(scaling["x_scale"])
    ym, ys = np.asarray(scaling["y_mean"]), np.asarray(scaling["y_scale"])
    out_cols = list(scaling["output_cols"])
    bnd = decision_bounds(w, config)

    # Initial values only fill the Pyomo model: the LP file sent to CPLEX carries no MIP start.
    m = pe.ConcreteModel()
    m.T = pe.Var(bounds=bnd["inlet_temp_c"], initialize=float(np.mean(bnd["inlet_temp_c"])))
    m.P = pe.Var(bounds=bnd["reactor_pressure_kpa"], initialize=float(np.mean(bnd["reactor_pressure_kpa"])))
    m.F = pe.Var(bounds=bnd["h2_flow_kgmole_h"], initialize=float(np.mean(bnd["h2_flow_kgmole_h"])))
    m.R = pe.Var(bounds=bnd["recycle_h2_purity_tee"], initialize=float(np.mean(bnd["recycle_h2_purity_tee"])))
    decisions = [m.T, m.P, m.F, m.R]
    phys = [w, *decisions]
    phys_bounds = [(w, w), *(bnd[d] for d in DECISIONS)]
    n_in = len(phys)
    scaled_bounds = [((lo - xm[i]) / xs[i], (hi - xm[i]) / xs[i]) for i, (lo, hi) in enumerate(phys_bounds)]
    m.x_scaled = pe.Var(range(n_in), bounds=lambda _m, i: scaled_bounds[i])
    for i in range(n_in):
        m.x_scaled[i].set_value(((w if i == 0 else pe.value(phys[i])) - xm[i]) / xs[i])
    m.scale_in = pe.Constraint(range(n_in), rule=lambda _m, i: _m.x_scaled[i] == (phys[i] - xm[i]) / xs[i])

    if region is not None:
        # At fixed blend a facet with no decision component is constant: it holds and is skipped, or it fails and the
        # blend lies outside the region.
        span = region.upper - region.lower
        unit = [(phys[i] - region.lower[i]) / span[i] for i in range(n_in)]
        w_part = region.normals[:, 0] * (w - region.lower[0]) / span[0] + region.offsets
        free = np.abs(region.normals[:, 1:]).sum(axis=1) > 1e-12
        if np.any(~free & (w_part > region.delta)):
            raise ValueError(f"w = {w}: the data region with delta = {region.delta} excludes this blend entirely.")
        # A facet that stays <= delta at every corner of the decision box can never bind and is left out.
        corners = box_corners(w, bnd)
        peak = (np.einsum("ij,kj->ik", (corners - region.lower) / span, region.normals) + region.offsets).max(axis=0)
        binding = free & (peak > region.delta)

        def facet(_m: pe.ConcreteModel, k: int) -> Any:
            if not binding[k]:
                return pe.Constraint.Skip
            return sum(float(region.normals[k, i]) * unit[i] for i in range(1, n_in)) + float(w_part[k]) <= region.delta

        m.data_region = pe.Constraint(range(len(region.offsets)), rule=facet)

    h = _attach_network(m, "h", onnx_path, scaled_bounds)
    h_out = list(h.outputs.keys())
    m.y = pe.Expression(out_cols, rule=lambda _m, c: h.outputs[h_out[out_cols.index(c)]] * ys[out_cols.index(c)]
                        + ym[out_cols.index(c)])

    if margin is not None:
        u = _attach_network(m, "u", margin.onnx_path, scaled_bounds)
        u_out = list(u.outputs.keys())

        def upper(c: str) -> Any:
            j = margin.target_cols.index(c)
            k = out_cols.index(c)
            return m.y[c] + margin.q_hat[j] * ys[k] * (margin.norm[j] * u.outputs[u_out[j]] + margin.floor[j])
    else:
        def upper(c: str) -> Any:
            return m.y[c]

    m.upper = pe.Expression(list(spec.limits), rule=lambda _m, c: upper(c))
    if goal_programme:
        # Lexicographic goal programme: stage 1 minimises one shared relative deviation from the limits, so a blend
        # whose limits cannot be met still gets a point; stage 2 caps the deviation there and minimises the objective.
        m.dev = pe.Var(domain=pe.NonNegativeReals, initialize=0.0, bounds=(0.0, deviation_cap))
        m.spec = pe.Constraint(list(spec.limits),
                               rule=lambda _m, c: _m.upper[c] <= spec.limits[c] * (1.0 + _m.dev))
    else:
        m.spec = pe.Constraint(list(spec.limits), rule=lambda _m, c: _m.upper[c] <= spec.limits[c])

    def quantity(name: str) -> Any:   # a network output where the network has it, else a linear response
        return m.y[name] if name in out_cols else m.aux[name]

    if responses is not None:
        m.aux = pe.Expression(list(responses.models), rule=lambda _m, k: _linear_expression(
            responses.models[k], w, decisions))
        m.t_out_limit = pe.Constraint(
            expr=m.aux["reactor_outlet_temp_c"] + responses.t_out_margin <= responses.t_out_limit)
        # Make-up hydrogen costs its production energy; hydrogen leaving to fuel gas returns its heating value.
        m.h2_cost = pe.Expression(expr=hydrogen_energy_kw(quantity("make_up_h2_kmol_h"), quantity("hydrogen_loss_kmol_h"),
                                                          config))
        m.e_real = pe.Expression(expr=m.y["e_total_kw"] + m.h2_cost)
        if make_up_cap is not None:
            # AUGMECON2: a weighted slack keeps every point strictly Pareto optimal.
            m.eps_slack = pe.Var(domain=pe.NonNegativeReals, initialize=0.0)
            m.make_up_cap = pe.Constraint(expr=quantity("make_up_h2_kmol_h") + m.eps_slack == make_up_cap)
        if life_floor is not None or objective == "catalyst_life_years":
            _add_catalyst_life(m, w, config, responses, life_floor)
    if objective == "catalyst_life_years":
        target = -m.ln_life
    elif objective == "e_real_kw":
        target = m.e_real
    elif objective == "deviation":
        target = m.dev
    elif objective in out_cols:
        target = m.y[objective]
    else:
        target = m.aux[objective]
    if augmecon_delta and (make_up_cap is not None or life_floor is not None):
        target = target - augmecon_delta * m.eps_slack / max(eps_range, 1e-9)
    m.obj = pe.Objective(expr=target, sense=pe.minimize)
    return m


def _add_catalyst_life(m: pe.ConcreteModel, w: float, config: ProcessConfig, responses: ProcessResponses,
                       life_floor: float | None) -> None:
    """ln L = ln(L_design / dT) + ln(headroom) + n ln(P R / pp_design), each ln held below its secants. life_floor
    (years) adds ln L - slack = ln(life_floor), the AUGMECON2 form; with no weight on the slack it is ln L >=
    ln(life_floor). When the model already has an epsilon slack the floor is the plain inequality.
    """
    n = config.life_h2_pressure_exponent
    head_hi = (responses.t_out_limit - responses.t_out_margin
               - least_over_box(responses.models["reactor_outlet_temp_c"], w, config))
    # Least headroom the floor allows, reached at the highest P R; without a floor 0.1 % of the largest headroom.
    head_lo = 1e-3 * abs(head_hi) if life_floor is None else (
        life_floor * config.cycle_temperature_rise_c / config.catalyst_design_life_years
        * (config.design_h2_partial_pressure_kpa / (m.P.ub * m.R.ub)) ** n)
    head_hi = max(head_hi, head_lo * 1.1)   # an unreachable floor stays infeasible through head_def
    m.head = pe.Var(bounds=(head_lo, head_hi), initialize=head_hi)
    m.head_def = pe.Constraint(expr=m.head == responses.t_out_limit - responses.t_out_margin
                               - m.aux["reactor_outlet_temp_c"])
    for name, z in (("head", m.head), ("p", m.P), ("r", m.R)):
        lo, hi = z.lb, z.ub
        s = pe.Var(bounds=(np.log(lo), np.log(hi)), initialize=np.log(hi))
        m.add_component(f"ln_{name}", s)
        m.add_component(f"ln_{name}_secants", pe.ConstraintList())
        for a, b in log_secants(lo, hi):
            getattr(m, f"ln_{name}_secants").add(s <= a * z + b)
    m.ln_life = pe.Expression(expr=np.log(config.catalyst_design_life_years / config.cycle_temperature_rise_c)
                              + m.ln_head + n * (m.ln_p + m.ln_r - np.log(config.design_h2_partial_pressure_kpa)))
    if life_floor is None:
        return
    if m.component("eps_slack") is None:
        m.eps_slack = pe.Var(domain=pe.NonNegativeReals, initialize=0.0)
        m.life_floor = pe.Constraint(expr=m.ln_life - m.eps_slack == np.log(life_floor))
    else:   # the slack already belongs to another epsilon constraint (make-up hydrogen front)
        m.life_floor = pe.Constraint(expr=m.ln_life >= np.log(life_floor))


class _NeosTimeout(BaseException):
    """A NEOS call ran past its time limit; a BaseException, so the client's own `except Exception` cannot swallow it."""


def _raise_timeout(_signum: int, _frame: Any) -> None:
    raise _NeosTimeout


NEOS_URL = "https://neos-server.org:3333"
# CPLEX solution status codes (CPLEX V22.1 manual): 101 optimal, 102 optimal within the MIP gap, 103 infeasible, 119
# infeasible or unbounded. NEOS does not state the CPLEX version it runs.
CPLEX_OPTIMAL, CPLEX_INFEASIBLE = (101, 102), (103, 119)


def _neos_lp_job(lp_text: str, email: str) -> str:
    from xml.sax.saxutils import escape

    return ("<document><category>milp</category><solver>CPLEX</solver><inputMethod>LP</inputMethod>"
            f"<email>{escape(email)}</email><LP><![CDATA[{lp_text}]]></LP>"
            "<options><![CDATA[set mip tolerances mipgap 1e-4]]></options><post><![CDATA[]]></post>"
            "<wantsol><![CDATA[yes]]></wantsol><comments><![CDATA[]]></comments></document>")


def solve_on_neos(  # noqa: PLR0911  (each return is a distinct, named NEOS outcome)
    model: pe.ConcreteModel, email: str, retries: int = 6, timeout_s: int = 300,
) -> SolveResult:
    """Send the MILP to CPLEX on NEOS as an LP file through XML-RPC (Pyomo's AMPL route failed on NEOS for every job).
    Relative MIP gap 1e-4, the CPLEX default, set explicitly. Returns optimal, infeasible or error. timeout_s bounds
    each call to the server, not the queue or solve time; a failed attempt kills its job before the next one is
    submitted.
    """
    import io
    import tempfile
    import xml.etree.ElementTree as ET
    import xmlrpc.client
    import zipfile

    if not email:
        raise ValueError("Set the NEOS_EMAIL environment variable: NEOS requires a contact e-mail for each job.")

    def call(fn: Any, *args: Any) -> Any:   # one server call under the alarm
        signal.alarm(timeout_s)
        try:
            return fn(*args)
        finally:
            signal.alarm(0)
    with tempfile.TemporaryDirectory() as tmp:
        lp_path = Path(tmp) / "model.lp"
        _, smap_id = model.write(str(lp_path), io_options={"symbolic_solver_labels": True})
        lp_text = lp_path.read_text()
    by_name = model.solutions.symbol_map[smap_id].bySymbol
    document = _neos_lp_job(lp_text, email)
    for attempt in range(1, retries + 1):
        t0 = time.perf_counter()
        previous = signal.signal(signal.SIGALRM, _raise_timeout)
        server, job, password = None, None, None
        try:
            server = xmlrpc.client.ServerProxy(NEOS_URL)
            job, password = call(server.submitJob, document)
            if not job:
                raise RuntimeError(f"NEOS refused the job: {password}")
            while call(server.getJobStatus, job, password) not in ("Done", "Error"):
                time.sleep(5)
            log = call(server.getFinalResults, job, password)
            log = log.data.decode(errors="ignore") if hasattr(log, "data") else str(log)
            archive = call(server.getOutputFile, job, password, "solver-output.zip")
            archive = archive.data if hasattr(archive, "data") else archive
        except (Exception, _NeosTimeout) as exc:  # noqa: BLE001  (xmlrpc and network errors have no common base)
            print(f"  NEOS attempt {attempt}/{retries} failed after {time.perf_counter() - t0:.0f} s: "
                  f"{type(exc).__name__} {str(exc)[:80]}", flush=True)
            if job:   # a job left running would compete with the resubmission; best effort, it may be gone already
                with contextlib.suppress(Exception, _NeosTimeout):
                    call(server.killJob, job, password)
            if attempt < retries:
                time.sleep(30.0 * attempt)
                continue
            return SolveResult("error", "exception", time.perf_counter() - t0, message=str(exc)[:300])
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, previous)
        seconds = time.perf_counter() - t0
        # NEOS answers a missing output file with a message string instead of the archive.
        try:
            names = zipfile.ZipFile(io.BytesIO(archive)).namelist()
            sol = zipfile.ZipFile(io.BytesIO(archive)).read("soln.sol") if "soln.sol" in names else None
        except (zipfile.BadZipFile, TypeError):
            sol = None
        if sol is None:
            if "infeasible" in log.lower():
                return SolveResult("infeasible", "no solution", seconds, message=log[-300:])
            return SolveResult("error", "no solution", seconds, message=log[-300:])
        root = ET.fromstring(sol)
        header = root.find("header").attrib
        code = int(header["solutionStatusValue"])
        if code in CPLEX_INFEASIBLE:
            return SolveResult("infeasible", header["solutionStatusString"], seconds)
        if code not in CPLEX_OPTIMAL:
            return SolveResult("error", header["solutionStatusString"], seconds, message=log[-300:])
        for var in root.iter("variable"):
            obj = by_name.get(var.attrib["name"])
            if obj is not None:
                obj.set_value(float(var.attrib["value"]), skip_validation=True)
        reported = float(header["objectiveValue"])
        if abs(pe.value(model.obj) - reported) > 1e-6 * max(1.0, abs(reported)):
            return SolveResult("error", "objective mismatch", seconds,
                               message=f"CPLEX {reported}, Pyomo {pe.value(model.obj)}")
        point = {"inlet_temp_c": pe.value(model.T), "reactor_pressure_kpa": pe.value(model.P),
                 "h2_flow_kgmole_h": pe.value(model.F), "recycle_h2_purity_tee": pe.value(model.R),
                 **{c: pe.value(model.y[c]) for c in model.y}}
        point.update({f"upper_{c}": pe.value(model.upper[c]) for c in model.upper})
        for name in ("e_real_kw", "h2_cost", "dev", "eps_slack", "ln_life"):
            comp = model.component(name if name != "e_real_kw" else "e_real")
            if comp is not None:
                point[name] = pe.value(comp)
        # Excess over the constraint as imposed: the limit, or limit x (1 + dev) in the goal programme.
        violations = [pe.value(model.spec[c].body) - pe.value(model.spec[c].upper) for c in model.spec]
        if model.component("aux") is not None:
            point.update({k: pe.value(model.aux[k]) for k in model.aux})
            violations.append(pe.value(model.t_out_limit.body) - pe.value(model.t_out_limit.upper))
        point["max_spec_violation"] = max(0.0, *violations)
        point["cplex_status"] = header["solutionStatusString"]
        return SolveResult("optimal", header["solutionStatusString"], seconds, point)
    return SolveResult("error", "retries exhausted", 0.0)


# g(x) <= 0 is active when g(x) >= -ACTIVE_TOL, the feasibility tolerance of CPLEX (1e-6 by default).
ACTIVE_TOL = 1e-6


@dataclass
class KKTResult:
    """Multipliers of the active constraints and the KKT residual, to be read against the objective gradient norm."""

    multipliers: dict[str, float]
    residual_norm: float
    gradient_norm: float


def kkt_multipliers(grad_objective: np.ndarray, constraints: list[dict[str, Any]]) -> KKTResult:
    """Multipliers of the active constraints from grad f + sum lambda_i grad g_i = 0: lambda_i is the rise of the
    optimal objective per unit tightening of constraint i. Bounded least squares over the active set; residual_norm
    against gradient_norm shows how well the point satisfies it. Equalities have free-sign multipliers; the ReLU
    kinks at the optimum enter this way, so the jump in gradient across a kink leaves no residual.
    """
    from scipy.optimize import lsq_linear

    active = [c for c in constraints if c.get("equality", False) or c["value"] >= -ACTIVE_TOL]
    g = np.asarray(grad_objective, dtype=float)
    if not active:
        return KKTResult({}, float(np.linalg.norm(g)), float(np.linalg.norm(g)))
    a = np.column_stack([np.asarray(c["gradient"], dtype=float) for c in active])
    lower = np.array([-np.inf if c.get("equality", False) else 0.0 for c in active])
    lam = lsq_linear(a, -g, bounds=(lower, np.full(len(active), np.inf)), method="bvls").x
    residual = float(np.linalg.norm(np.einsum("ij,j->i", a, lam) + g))
    return KKTResult({c["name"]: float(v) for c, v in zip(active, lam)}, residual, float(np.linalg.norm(g)))


def bound_constraints(point: dict[str, float], w: float, config: ProcessConfig) -> list[dict[str, Any]]:
    """The decision bounds at blend w as g <= 0 with gradients."""
    out = []
    bounds = decision_bounds(w, config)
    for j, (var, (lo, hi)) in enumerate(bounds.items()):
        e = np.zeros(len(bounds))
        e[j] = 1.0
        out.append({"name": f"{var}:lower", "value": lo - point[var], "gradient": -e})
        out.append({"name": f"{var}:upper", "value": point[var] - hi, "gradient": e})
    return out


def active_bounds(point: dict[str, float] | pd.Series, w: float, config: ProcessConfig) -> list[tuple[str, str]]:
    """Decision bounds the point lies on, within ACTIVE_TOL, as (decision, "lower" | "upper")."""
    found = []
    for var, (lo, hi) in decision_bounds(w, config).items():
        if point[var] <= lo + ACTIVE_TOL:
            found.append((var, "lower"))
        elif point[var] >= hi - ACTIVE_TOL:
            found.append((var, "upper"))
    return found


def run_coker_sweep(
    levels: list[float], activation: str, formulation: str, onnx_path: str, scaling: dict[str, Any],
    config: ProcessConfig, spec: Specification, margin: ConformalMargin | None, email: str, out_csv: str | Path,
    objective: str = "e_real_kw", responses: ProcessResponses | None = None, case: str = "base",
    make_up_caps: dict[float, float] | None = None, augmecon_delta: float = 0.0,
    eps_ranges: dict[float, float] | None = None, goal_programme: bool = False,
    region: DataRegion | None = None, deviation_caps: dict[float, float] | None = None,
    life_floors: dict[float, float] | None = None,
) -> pd.DataFrame:
    """Solve one (network, formulation, case) at every level and appends each level to out_csv when done. Levels
    already solved or proven infeasible are skipped, so an interrupted run resumes; errors are retried.
    """
    out_csv = Path(out_csv)
    done = pd.read_csv(out_csv) if out_csv.exists() else pd.DataFrame()
    if not done.empty:
        done = done[(done.network == activation) & (done.formulation == formulation) & (done.objective == objective)
                    & (done.case == case) & done.status.isin(["optimal", "infeasible"])]  # errors are retried
    rows = []
    for w in levels:
        if not done.empty and float(w) in set(done.coker_percent.astype(float)):
            continue
        model = build_operating_point_model(
            w, onnx_path, scaling, config, spec, margin, objective=objective, responses=responses,
            make_up_cap=(make_up_caps or {}).get(w), augmecon_delta=augmecon_delta,
            eps_range=(eps_ranges or {}).get(w, 1.0), goal_programme=goal_programme,
            region=region, deviation_cap=(deviation_caps or {}).get(w), life_floor=(life_floors or {}).get(w))
        if goal_programme and objective != "deviation" and (deviation_caps or {}).get(w) is None:
            raise ValueError(f"w = {w}: the second stage of the goal programme needs the stage-1 deviation as its cap.")
        best = solve_on_neos(model, email)
        if responses is not None and "reactor_outlet_temp_c" in best.point:
            best.point["catalyst_life_years"] = float(catalyst_life_years(
                responses.t_out_limit - responses.t_out_margin - best.point["reactor_outlet_temp_c"],
                best.point["reactor_pressure_kpa"], best.point["recycle_h2_purity_tee"], config))
        row = {"network": activation, "formulation": formulation, "objective": objective, "case": case,
               "solver": "cplex", "omlt_formulation": "bigm",
               "coker_percent": float(w), "region_delta": region.delta if region is not None else np.nan,
               "status": best.status,
               "termination": best.termination, "solve_seconds_total": best.solve_seconds, "message": best.message,
               **best.point}
        rows.append(row)
        table = pd.concat([pd.read_csv(out_csv), pd.DataFrame([row])], ignore_index=True) if out_csv.exists() \
            else pd.DataFrame([row])
        table.to_csv(out_csv, index=False)  # rewritten whole, so rows with different columns stay aligned
        print(f"{activation:8s} {formulation:6s} {case:12s} w={w:4.1f}: {row['status']:15s} "
              f"{objective}={row.get('dev' if objective == 'deviation' else objective, float('nan')):9.4g}", flush=True)
    return pd.DataFrame(rows)
