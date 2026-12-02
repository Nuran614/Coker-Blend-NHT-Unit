"""Process constants, file paths and figure style shared by the notebook and src. Sources of every value are in
METHODOLOGY.md.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType

import matplotlib as mpl
from matplotlib import font_manager


@dataclass(frozen=True)
class ProcessConfig:
    """Column names, sampling ranges, cleaning tolerances and the product specifications."""
    # Network inputs. The purity is the recycle-gas H2 purity the purge reached, so it is set by the operator through
    # the purge, like T, P and the gas flow.
    input_cols: tuple[str, ...] = (
        "coker_percent",
        "inlet_temp_c",
        "reactor_pressure_kpa",
        "h2_flow_kgmole_h",
        "recycle_h2_purity_tee",
    )

    output_cols: tuple[str, ...] = (
        "product_sulfur_ppm",
        "product_nitrogen_ppm",
        "product_olefin_vol_pct",
        "ron_loss",
        "e_total_kw",
        # Hydrogen terms of the energy objective. They bend where the purge stops (low H2/HC), so they are network
        # outputs rather than linear responses.
        "make_up_h2_kmol_h",
        "hydrogen_loss_kmol_h",
    )

    # Fifth campaign: 31 blend levels x 129 runs = 3,999 design points, 3,991 accepted (rejects in
    # hysys_dataset_rejects.csv).
    expected_n_samples: int = 3991
    # Strata of the design audit are those of the 31 x 129 design, not of the accepted rows.
    design_runs_per_level: int = 129
    sr_flow_baseline_m3_h: float = 160.0   # constant straight-run flow; coker flow = 160 w / (100 - w)
    # Sampled ranges of the H2/HC ratio (Sm3/m3) and of the purity target (WINCOM.py SamplingConfig).
    design_ratio_bounds: tuple[float, float] = (50.0, 225.0)
    design_purity_bounds: tuple[float, float] = (0.70, 0.85)
    # WINCOM.py stores the energy columns to this many decimals; the identity tolerances follow from it.
    recorded_decimals: int = 2
    max_outlet_temp_c: float = 399.0   # reactor design temperature; the data generator rejects hotter runs
    # Near 343 C H2S recombines with olefins into mercaptans. HYSYS does not model this, so it is a constraint on the
    # outlet-temperature response.
    recombination_outlet_temp_c: float = 343.0

    # Header in hysys_dataset.csv -> internal column name.
    scientific_to_legacy_cols: Mapping[str, str] = field(
        default_factory=lambda: MappingProxyType({
            "coker_blend_ratio_pct": "coker_percent",
            "coker_feed_flow_m3_h": "coker_flow_m3_h",
            "total_liquid_feed_flow_m3_h": "total_feed_m3_h",
            "reactor_inlet_temperature_c": "inlet_temp_c",
            "reactor_operating_pressure_kpa": "reactor_pressure_kpa",
            "hydrogen_feed_molar_flow_kgmole_h": "h2_flow_kgmole_h",
            "hydrogen_feed_std_flow_sm3_h": "h2_flow_stdm3_h",
            "liquid_hourly_space_velocity_h1": "lhsv_h1",
            "hydrogen_to_hydrocarbon_ratio_sm3_m3": "h2_hc_ratio",
            "feed_sulfur_concentration_ppm": "feed_sulfur_ppm",
            # Specifications apply to the reformer feed (stripped liquid, G cells); the reactor effluent (B cells)
            # keeps its own name.
            "liquid_product_sulfur_concentration_ppm": "product_sulfur_ppm",
            "product_sulfur_concentration_ppm": "effluent_sulfur_ppm",
            "feed_nitrogen_concentration_ppm": "feed_nitrogen_ppm",
            "liquid_product_nitrogen_concentration_ppm": "product_nitrogen_ppm",
            "product_nitrogen_concentration_ppm": "effluent_nitrogen_ppm",
            "reactor_inlet_olefin_content_wt_pct": "reactor_inlet_olefin_wt_pct",
            "liquid_product_olefin_content_vol_pct": "product_olefin_vol_pct",
            "reactor_effluent_olefin_content_wt_pct": "effluent_olefin_wt_pct",
            "feed_research_octane_number": "feed_octane",
            "product_research_octane_number": "product_octane",
            "research_octane_number_loss": "ron_loss",
            "reactor_outlet_temperature_c": "outlet_temp_c",
            "reactor_bed_temperature_rise_c": "delta_t_c",
            "coker_feed_pump_power_kw": "q_coker_kw",
            "straight_run_pump_power_kw": "q_sr_kw",
            "wash_water_pump_power_kw": "q_wash_water_kw",
            "recycle_gas_compressor_power_kw": "qc1_kw",
            "make_up_compressor_power_kw": "make_up_compressor_kw",
            "air_cooler_heat_duty_kw": "ac100_duty_kw",
            "air_cooler_fan_power_kw": "ac100_fan_kw",
            "fired_heater_absorbed_duty_kw": "fh100_duty_kw",
            "total_electrical_power_kw": "w_elec_total_kw",
            "furnace_fuel_energy_duty_kw": "q_furnace_fuel_kw",
            "total_energy_consumption_kw": "e_total_kw",
            "hydrogen_loss_kgmole_h": "hydrogen_loss_kmol_h",
            "reactor_mass_balance_error_fraction": "mass_balance_error",
            "simulation_converged_status": "is_converged",
            "thermodynamic_validity_status": "is_physically_valid",
        })
    )

    phys_coker_bounds: tuple[float, float] = (5.0, 35.0)
    phys_temp_bounds: tuple[float, float] = (280.0, 310.0)
    phys_pressure_bounds: tuple[float, float] = (2500.0, 3500.0)   # below 2500 kPa the flowsheet does not converge
    # design_ratio_bounds at the extreme blends: 50 Sm3/m3 at w = 5, 225 Sm3/m3 at w = 35.
    phys_h2_flow_bounds: tuple[float, float] = (356.16, 2342.40)
    # Purity reached: never below the 0.70 minimum, and up to 0.921 where the gas rate is so low that no purge is
    # needed and the purity stays above its target.
    phys_purity_bounds: tuple[float, float] = (0.70, 0.93)

    # Catalyst cycle length L = L_design (T_lim - T_out) / dT_cycle (P R / pp_design)^n (src.optimization.
    # catalyst_life_years): the design life of the unit, 5 years at P R = 2,800 kPa (3,500 kPa x 0.80) and the usual
    # start-to-end-of-run rise of the bed temperature, longer at a higher H2 partial pressure.
    catalyst_design_life_years: float = 5.0
    cycle_temperature_rise_c: float = 30.0
    design_h2_partial_pressure_kpa: float = 2800.0
    life_h2_pressure_exponent: float = 1.07
    # Shortest cycle accepted at any blend: the usual cycle of a naphtha hydrotreater on silicon-free feed.
    minimum_cycle_years: float = 3.0

    molar_to_stdm3: float = 23.64434    # Sm3/kmol at 15 °C, 101.325 kPa; identical to WINCOM.py

    # Hard upper limits on the hydrotreated naphtha (reformer feed).
    spec_limits: Mapping[str, float] = field(default_factory=lambda: MappingProxyType({
        "product_sulfur_ppm": 0.5,             # ppmw
        "product_nitrogen_ppm": 0.5,           # ppmw
        "product_olefin_vol_pct": 1.0 / 2.2,   # vol%: bromine number < 1 cg/g, divided by 2.2
    }))
    # RON loss is reported, not constrained: the reformer makes the octane.
    conformal_alpha_joint: float = 0.10   # joint miscoverage over the constrained outputs (Bonferroni split)
    conformal_seed: int = 42              # split of the holdout into calibration and coverage-test halves

    # Licensor ranges, checked against the optima, not imposed: H2/HC 40-500 Nm3/m3, pressure 2,063-3,534 kPa,
    # inlet at least 315 C.
    h2_hc_source_limits: tuple[float, float] = (40.0, 500.0)
    uop_pressure_range_kpa: tuple[float, float] = (2063.0, 3534.0)
    uop_min_inlet_temp_c: float = 315.0

    # Energy to make make-up hydrogen by steam methane reforming: natural gas as feed (0.12 GJ/kg) and fuel
    # (0.06 GJ/kg), times 2.01588 kg/kmol. Its electricity is left out: the make-up compressor is in e_total_kw.
    hydrogen_production_energy_kj_per_kmol: float = (0.12 + 0.06) * 1.0e6 * 2.01588
    # Lower heating value of H2. Purge and dissolved hydrogen go to fuel gas, so this energy comes back.
    hydrogen_lhv_kj_per_kmol: float = 241826.0

    # AUGMECON2 weight on the slack of the epsilon constraint, and the number of grid points.
    augmecon_delta: float = 1e-3
    augmecon_steps: int = 11

    def input_bounds(self) -> dict[str, tuple[float, float]]:
        """Bounds of every network input in input_cols order: sampling ranges, F from H2/HC at the extreme blends."""
        return {
            "coker_percent": self.phys_coker_bounds,
            "inlet_temp_c": self.phys_temp_bounds,
            "reactor_pressure_kpa": self.phys_pressure_bounds,
            "h2_flow_kgmole_h": self.phys_h2_flow_bounds,
            "recycle_h2_purity_tee": self.phys_purity_bounds,
        }


@dataclass(frozen=True)
class PipelinePaths:
    """Input file, cleaned corpus and output folders, relative to the project root."""
    raw_data_path: str = "data/hysys_dataset.csv"
    clean_data_path: str = "data/hysys_cleaned_dataset.csv"
    figures_dir: str = "manuscript/figures"
    models_dir: str = "exported_models"
    reports_dir: str = "reports_methodology"

    def ensure_directories(self) -> None:
        """Create the figure, model and report folders if they do not exist."""
        for path in (self.figures_dir, self.models_dir, self.reports_dir):
            Path(path).mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class PlotStyleConfig:
    """Journal figure style: 9 pt Times, embedded fonts, printed size, lines of at least 0.3 pt, 144 mm text width."""
    text_width_mm: float = 144.0
    input_matrix_width_mm: float = 144.0  # the 5 x 5 input-coverage matrix needs the full text width for 9 pt tick labels
    font_family: str = "Times New Roman"
    font_size_pt: float = 9.0

    def require_font(self) -> None:
        """Raise if a face of the journal font is missing, so that no fallback typeface is embedded."""
        for weight in ("normal", "bold"):
            for style in ("normal", "italic"):
                font_manager.findfont(
                    font_manager.FontProperties(family=self.font_family, weight=weight, style=style),
                    fallback_to_default=False,
                )

    def apply_publication_style(self) -> None:
        """Set the matplotlib rcParams of the journal style."""
        self.require_font()
        family, size = self.font_family, self.font_size_pt
        mpl.rcParams.update({
            "font.family": "serif",
            "font.serif": [family],
            "mathtext.fontset": "custom",
            "mathtext.rm": family,
            "mathtext.it": f"{family}:italic",
            "mathtext.bf": f"{family}:bold",
            "mathtext.cal": f"{family}:italic",
            "mathtext.sf": family,
            "mathtext.tt": family,
            "mathtext.default": "it",
            "font.size": size,
            "axes.labelsize": size,
            "axes.titlesize": size,
            "xtick.labelsize": size,
            "ytick.labelsize": size,
            "legend.fontsize": size,
            "figure.titlesize": size,
            "axes.linewidth": 0.6,
            "axes.edgecolor": "#222222",
            "lines.linewidth": 1.0,
            "grid.linewidth": 0.4,
            "patch.linewidth": 0.5,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.dpi": 1000,
        })
