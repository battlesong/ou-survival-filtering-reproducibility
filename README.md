# Survival-conditioned filtering for an Ornstein–Uhlenbeck process with an absorbing boundary

This archive reproduces the five figures, ten tables and numerical macros in the English article. The experiments simulate a scalar diffusion with known parameters. No fitted neural network, training split, private data or external download is involved.

## Run

Use CPython 3.12 in an isolated environment. The reference machine used Python 3.12.7 on Windows and an AMD Ryzen 9 3900X. From the directory containing this file, run

    python -m pip install -r requirements.txt
    python reproduce.py render printed
    python reproduce.py checks verification
    python reproduce.py full rerun

Each command creates a new directory. Choose a different name if one already exists. The commands are independent.

* **render** copies the supplied CSV and JSON files to printed/results and rebuilds the figures under printed/output/figures_en and the tables and numbers_mathB_v6.tex under printed/output/tables. The TeX fragments use the main article's preamble. Copy them and the figure PDFs next to main_en.tex in the separate LaTeX source archive to recompile. Matplotlib substitutes a locally available serif font if Times New Roman is unavailable.
* **checks** runs symbolic identities, high-precision reflection and projection calculations, the refined upper bound calculation and a truncated-normal CRPS check. The primary CRPS comparison is against mpmath. In extreme tails the optional comparison with scoringrules can emit divide-by-zero or invalid-value warnings. Such values are recorded as missing. See results/crps_check_v5r1.json for the two tolerance tests.
* **full** executes these checks first, simulates the cohorts and compares the filters, then regenerates every display. The run manifest records seeds and configuration, including the grid, measurement noise, sampling intervals and simulation sizes. The launcher limits BLAS and OpenMP threads to one and defaults to at most twelve Numba threads. Set NUMBA_NUM_THREADS before launch to restrict it further. Runtime measurements use the serial routines. They vary with system load. Use render for the reported times.

## What each display uses

| Item | Files in reference (CSV stems omit _v5) | Calculation |
|---|---|---|
| Figure 1, Table B.2 | table1_bridge_sandwich, table1b_global_rates | Convert crossing to survival by complementing and reversing bounds. Compare half-width and Volterra error on logarithmic axes. |
| Figure 2 | representative_trajectory | A selected simulated path with large readings. The shaded bands show the mean plus or minus 1.96 posterior standard deviations. The upper BC-SKF band is clipped at the barrier. |
| Figure 3, Tables 2, B.5, B.6 | table2c_kernel_ablation, table4b_regime_sweep | Five matched kernel comparisons and thirteen parameter settings. Percent reduction is relative to PT-KF. Intervals resample whole trajectories in pairs. |
| Figure 4, Tables 4, B.3 | table3_pareto_timing | Median time per active step and mean absolute deviation from the reference. Bars extend half the IQR to each side. The reference has zero discrepancy and is shown as a vertical time marker. Alternating steps appear in the tables. The particle routine includes scoring. |
| Figure B.1, Table B.1 | table3b_spike_quadrature_stress, table2_first_step_bl | Single-step errors at large readings and short intervals. |
| Table 1 | table2_survival_filtering, table2_b_equals_mu, table2_bootstrap_cis | Step-pooled state and distribution scores. High readings satisfy Y ≥ b − 0.25. |
| Table 3 | table2_near_wall_diag | Empirical frequencies, projected and discrete probabilities, quantiles and interval summaries. |
| Table B.4 | table4a_delta_ablation | Sampling interval comparison at fixed horizon. |

Remaining inputs support the numerical statements, grid comparisons and analytic checks. Repeated paths in the kernel and parameter comparisons are included in the run totals. The archived manifest describes the historical simulation and its original script hash. The distributed code uses portable paths and evaluates boundary loss from the generator's negative column sums. The six rows of table2a_pde_decoupled_audit_v5.csv include recomputed left and right losses and balance residuals. This diagnostic leaves the state propagation unchanged.

## Source files

- src/simulation.py contains the bridge kernel, truncation, quadrature, filtering, reference solvers, simulation and bootstrap procedures.
- src/theory.py, src/reflection.py, src/bound.py and src/scores.py check selected identities and numerical calculations.
- src/display.py and src/paper_figure_style.py render the reported data at the manuscript widths. Use the launcher to avoid writing into an existing run.

Run python compare_results.py rerun/results to compare the numeric CSV output with the reference. Time columns are reported separately. Differences can arise from floating-point libraries and CPU scheduling.

The authors used Kimi K3.1 (Moonshot AI) to assist with language polishing, program construction and LaTeX scaffolding. All simulation results, figures and tables are produced by the supplied numerical routines.

