# The Missing Axis: Anthropic’s “AI Acceleration” Is a Log-Linear Spend & Energy Curve

On December 10, 2026, Anthropic published an “unaffiliated” research post [1] and working paper [2] from Stanford researchers (on leave at The Anthropic Institute, p. 1 fn. *) estimating a 69% chance that Anthropic’s internal capability index (AECI) crosses **300 by the end of 2028** (pp. 1, 5, Fig. 2). Across the entire paper, AECI is plotted against **calendar time**, never **compute spend** or **energy**. When training compute spend grows nearly **4× per year**, calendar time is just $\log(\text{spend})$—making ordinary diminishing returns look like recursive self-improvement.

Putting dollars and terawatt-hours on the x-axis—using Anthropic’s **non-inference (training & R&D) compute spend** (`Total Compute − Cost of Revenue` from SEC Form S-1/A [3, 4], growing at **3.95×/year** from FY2024 through Q3 2026)—flattens the “takeoff” on Anthropic’s own numbers, with zero metric conversion required.

---

## 1. Anthropic’s Own AECI vs. Training Spend

![Anthropic Internal AECI vs. Annualized Training/R&D Compute Spend](anthropic_aeci_vs_training_spend.png)

* **Linear spend (Panel A):** Even on Anthropic’s internal AECI, returns per dollar diminish sharply—each additional $10B buys fewer AECI points than the last.
* **Log spend (Panel B):** Plotting all **18 frontier models** from Working Paper 2026-04 Figure 1 [2, p. 2] against $\log_{10}(\text{spend})$ collapses 2024–2026 onto a straight line: **+37.6 AECI per 10× spend** (+11.3 per doubling), with **$R^2 = 0.984$** through Q3 2026 ($n = 16$) and **$R^2 = 0.986$** across all 18 models (RMSE = 2.32). *(Public Epoch ECI [5] obeys the same log-linear law on its own scale: +27.7 ECI / 10× spend, $R^2 = 0.983$.)*
* **No Model 7 regime break:** Q4 2026 spend is not yet reported, but extending the 3.95×/yr ramp into November 2026 puts **Model 6** dead on trend (**+0.5 AECI**) and **Model 7** (185.9) just **+2.8 AECI** (1.2× RMSE) above the Q3 trend—smaller than Claude 3.7 Sonnet’s **+2.9** residual in February 2025.

---

## 2. Training Energy & the Absurdity of Extrapolating to 2028

![What the Researchers' 2028 Estimate Costs in Energy and GDP](anthropic_aeci_energy_extrapolation.png)

In modern AI data centers, servers account for ~60% of annualized TCO, facilities/networking ~34%, and **direct electricity ~6%** [6]. At an industrial power price of $0.075/kWh ($75M/TWh), every **$1B/yr** of training compute spend corresponds to **~0.80 TWh/yr** of electricity (5%–10% share band shown in Panel A), putting Q3 2026 training at ~24 TWh/yr and Model 7 at ~33 TWh/yr (~3.7 GW continuous).

Holding the empirical scaling slope (+37.6 AECI per 10× spend/energy) constant and extrapolating to the **researchers’ end-of-2028 estimate (AECI = 300)** [2, p. 5, Fig. 2] exposes the physical absurdity (Panel B):

* **Researchers’ 2028 estimate (AECI = 300):** Requires **~$52 trillion/year** in training spend (**41% of global GDP**, or **1.6× the entire U.S. economy** [7]) and **~41,600 TWh/year** of electricity (**1.4× all electricity generated on Earth**, or **~10× the entire U.S. grid** [8]). *(On public Epoch ECI’s flatter +27.7 slope, ECI = 300 requires $1.80 quadrillion/yr—14× global GDP—and ~48× world electricity.)*

Until a model breaks cleanly above the $\log(\text{spend})$ and $\log(\text{energy})$ line *after* Q4 2026 financials are disclosed, the researchers’ “acceleration” estimate is indistinguishable from an exponential capital and power ramp.

---

## Citations

1. **Anthropic (Dec 10, 2026).** *Understanding the acceleration in AI capabilities* (blog post summarizing the 219-scenario projections and AECI = 300 by end of 2028). https://www.anthropic.com/research/acceleration-in-ai-capabilities
2. **Jones, C. I., Hermle, J., Jones, B. F., Korinek, A., Tonetti, C., & McCrory, P. (Dec 10, 2026).** *Recursive Self-Improvement and the Pace of AI Progress*, The Anthropic Institute Working Paper 2026-04: Abstract (p. 1, AECI ≈ 186 today, 69% crossing 300 by end of 2028); **Figure 1** (p. 2, 18 frontier AECI models as of Dec 4, 2026, including Model 6 and Model 7); **Figure 2** (p. 5, 219 scenario paths to 300); **Figure 4** (p. 12); **Table D1** (p. 43, 18-point least-squares fits). https://www.anthropic.com/research/working-papers/2026-04/recursive-self-improvement-and-the-pace-of-ai-progress.pdf
3. **Anthropic, PBC (Nov 2, 2026).** *Form S-1/A Registration Statement, Amendment No. 1*, SEC EDGAR: **Consolidated Statements of Operations** (`Cost of revenue`) and **Note 8** (*Compute and infrastructure* commitments and quarterly/annual spend through Q3 2026). https://www.sec.gov/Archives/edgar/data/2130357/000162828026068676/anthropicpbc-sx1ax1.htm
4. **Epoch AI (Nov 18, 2026).** *Anthropic's compute spending is increasing by 4x per year, outpacing OpenAI's 3x* (Data table: *Annualized compute spend of Anthropic and OpenAI*, FY2023–Q3 2026, $9,863M / $39.45B annualized in Q3 2026). https://epoch.ai/data-insights/anthropic-openai-compute-spend-growth
5. **Epoch AI (2026).** *Epoch Capabilities Index (ECI)* leaderboard (public ECI scores for Claude 3 Opus through Fable 5.2). https://epoch.ai/eci
6. **Epoch AI (2025–2026).** *1 GW AI Data Center TCO & Power Scaling Analyses* (~60% annualized TCO in servers/accelerators; power/cooling and facilities breakdown). https://epoch.ai/data-insights/anthropic-openai-compute-spend-growth & https://epoch.ai/trends
7. **International Monetary Fund (2026).** *World Economic Outlook (WEO)*, 2026 nominal GDP projections: Global GDP ≈ $128.0T, U.S. GDP ≈ $32.6T. https://www.imf.org/en/Publications/WEO
8. **IEA & Ember (2025–2026).** *Global Electricity Review* & *Electricity 2026* (~29,000–30,000 TWh/yr global electricity generation; ~4,300 TWh/yr U.S. electricity; ~180,000 TWh/yr global primary energy). https://www.iea.org/ & https://ember-energy.org/
9. **METR (Nov 5, 2026).** *Independent Assessment of AI R&D Acceleration at Anthropic* (assessment of internal AECI benchmark saturation and coding/math skew). https://metr.org/blog/2026-11-05-anthropic-ai-rd-acceleration-assessment/
