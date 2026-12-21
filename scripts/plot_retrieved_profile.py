"""The standard figure of one retrieved profile r_e(tau), from a worker's sidecar.

Curves, in absolute optical depth (0 at the cloud top): the in-situ truth (grey); the prior mean on the pre-retrieved
tau_bot (orange, dashed); the best-fit adiabat, the best adiabatic fit to the truth on its own tau_bot (green,
dash-dot); the retrieval on its retrieved tau_bot (blue), its nodes and base with their 1-sigma errors; the truth's
base (black star). With PLOT_2PT=1 and a multi-point retrieval, the two-point retrieval of the same run is overlaid
(purple), its top and base with their 1-sigma errors. The title gives chi2 / m, tau_bot and the DOFS.

Usage: plot_retrieved_profile.py <index> [config=A] [parts_dir=.] [out=<parts_dir>/<index>_<config>.png]
Env:   PLOT_2PT=1 (the overlay), PLOT_XLIM / PLOT_YLIM="lo,hi" (fixed axes, to compare figures)
"""
import os
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                         # noqa: E402


def main(index, config, parts_dir, out):
    z = np.load(Path(parts_dir) / f"{index}_{config}.npz")
    k = int(z["k"])
    s_knots = np.append(z["s_grid"], 1.0)
    tau_bot, truth_tau_bot = float(z["tau_bot_ret"]), float(z["truth_tau_bot"])
    s_dense = z["s_dense"]
    error = np.sqrt(np.diag(z["S_hat_log"]))                         # Relative errors of r_e: the state is ln r_e
    # The prior mean on the pre-retrieved tau_bot: on the climatological tau_bot it would end at another depth
    x_a = np.exp(z["x_a_log"])
    re_prior = np.interp(s_dense, s_knots, x_a[:k + 1] ** 5) ** 0.2

    fig, ax = plt.subplots(figsize=(7, 8))
    ax.plot(z["truth_re"], z["truth_tau"], color="grey", lw=1.3, label="truth")
    ax.plot(re_prior, s_dense * float(z["tau_bot_pre"]), color="tab:orange", ls="--", lw=1.8, label="prior")
    ax.plot(z["re_adia_dense"], s_dense * truth_tau_bot, color="tab:green", ls="-.", lw=1.6, label="Best-fit adiabat")
    if os.environ.get("PLOT_2PT") and k > 1:
        z2 = np.load(Path(parts_dir) / f"{index}_2pt.npz")
        tau_bot_2 = float(z2["tau_bot_ret"])
        error_2 = np.sqrt(np.diag(z2["S_hat_log"]))
        ax.plot(z2["re_ours_dense"], s_dense * tau_bot_2, color="tab:purple", lw=2.2,
                label=f"2-point ret, $\\chi^2/m$={float(z2['chi2_red']):.2g}")
        r_2 = np.array([float(z2["re_nodes_ret"][0]), float(z2["r_base_ret"])])
        ax.errorbar(r_2, [0.0, tau_bot_2], xerr=r_2 * error_2[:2], fmt="o", color="tab:purple", ms=9, capsize=3,
                    zorder=5)
    ax.plot(z["re_ours_dense"], s_dense * tau_bot, color="tab:blue", lw=2.2,
            label="Multi-point ret" if k > 1 else "2-point ret")
    ax.plot(float(z["truth_r_base"]), truth_tau_bot, "*", color="k", ms=15, zorder=7, label="truth base")
    ax.errorbar(z["re_nodes_ret"], z["s_grid"] * tau_bot, xerr=z["re_nodes_ret"] * error[:k], fmt="o",
                color="tab:blue", ms=6, capsize=3, zorder=6)
    ax.errorbar([float(z["r_base_ret"])], [tau_bot], xerr=[float(z["r_base_ret"]) * error[k]], fmt="s",
                color="tab:blue", ms=10, capsize=3, zorder=7, label=r"Ret base $\pm1\sigma$")
    if max(tau_bot, truth_tau_bot) > 5.0:                               # Below tau 5 the core is veiled
        ax.axhline(5.0, ls=":", color="k", alpha=0.5, lw=1.2)
        ax.text(0.015, 5.0, "Veiling onset", color="k", alpha=0.6, fontsize=9.5, ha="left", va="bottom",
                transform=ax.get_yaxis_transform())
    if os.environ.get("PLOT_XLIM"):
        ax.set_xlim(*[float(v) for v in os.environ["PLOT_XLIM"].split(",")])
    if os.environ.get("PLOT_YLIM"):
        ax.set_ylim(*[float(v) for v in os.environ["PLOT_YLIM"].split(",")])
    ax.invert_yaxis()
    ax.set_xlabel(r"$r_e$ [µm]")
    ax.set_ylabel(r"optical depth $\tau$")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9, loc="best")
    ax.set_title(f"idx-{index} ({str(z['flight'])})  $\\chi^2/m$={float(z['chi2_red']):.3f},  "
                 f"$\\tau_\\mathrm{{bot}}$={tau_bot:.2f} (truth {truth_tau_bot:.2f}),  DOFS={float(z['dofs']):.2f}",
                 fontsize=11)
    fig.tight_layout()
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    print("saved", out)


if __name__ == "__main__":
    index = int(sys.argv[1])
    config = sys.argv[2] if len(sys.argv) > 2 else "A"
    parts_dir = sys.argv[3] if len(sys.argv) > 3 else "."
    main(index, config, parts_dir, sys.argv[4] if len(sys.argv) > 4 else str(Path(parts_dir) / f"{index}_{config}.png"))
