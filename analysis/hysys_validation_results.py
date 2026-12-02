# HYSYS re-simulation of the optima, in the form Cell 7 (src/figure_pipeline.py) reads:
#   reports_methodology/hysys_validation_results.csv  one row per accepted point: point_id, point_kind and
#                                                     hysys_<col> for the outputs, E_real and the catalyst cycle
# Input: hysys_validation_raw.csv from HYSYS_RESIM.py. The raw columns get the internal names and the cutter
# correction of the corpus (src/data.py), so a re-simulated value means what the corpus value means.
import sys
from pathlib import Path

import pandas as pd

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from src.config import ProcessConfig  # noqa: E402
from src.data import add_make_up_hydrogen  # noqa: E402
from src.optimization import catalyst_life_years, hydrogen_energy_kw  # noqa: E402

COLUMNS = ("product_sulfur_ppm", "product_nitrogen_ppm", "product_olefin_vol_pct", "ron_loss", "e_total_kw",
           "make_up_h2_kmol_h", "hydrogen_loss_kmol_h", "outlet_temp_c", "recycle_h2_purity_tee", "e_real_kw",
           "catalyst_life_years")


def convert(raw: pd.DataFrame, config: ProcessConfig) -> pd.DataFrame:
    """Accepted rows only, renamed and corrected as the corpus, with E_real and the catalyst cycle added."""
    ok = raw[raw["accepted"].astype(str).str.lower() == "true"]
    df = add_make_up_hydrogen(ok.rename(columns=dict(config.scientific_to_legacy_cols)))
    df["e_real_kw"] = df["e_total_kw"] + hydrogen_energy_kw(df["make_up_h2_kmol_h"], df["hydrogen_loss_kmol_h"], config)
    df["catalyst_life_years"] = catalyst_life_years(config.recombination_outlet_temp_c - df["outlet_temp_c"],
                                                    df["reactor_pressure_kpa"], df["recycle_h2_purity_tee"], config)
    return pd.concat([df[["point_id", "point_kind"]], df[list(COLUMNS)].add_prefix("hysys_")], axis=1)


if __name__ == "__main__":
    raw = pd.read_csv(root / "data" / "hysys_validation_raw.csv")
    result = convert(raw, ProcessConfig())
    out = root / "reports_methodology" / "hysys_validation_results.csv"
    result.to_csv(out, index=False)
    rejected = raw[raw["accepted"].astype(str).str.lower() != "true"]
    print(f"{len(result)} accepted of {len(raw)} written to {out}")
    for _, r in rejected.iterrows():
        print(f"  rejected {r['point_id']}: {r['reasons']}")
