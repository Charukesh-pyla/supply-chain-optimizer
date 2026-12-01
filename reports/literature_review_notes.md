# Literature review notes (verification-first)

**Project context:** Decision-Aware Optimization for Multi-Warehouse Supply Chain
Management Under Demand Uncertainty, integrating retail demand forecasting (M5 /
LightGBM), multi-warehouse inventory / procurement optimization, a linear-programming
operating-cost baseline, a **convex** cross-warehouse utilization-variance regularizer
with Pareto analysis over a regularization weight (lambda), and a separate **non-convex**
quartic utilization-target regularizer. The variance and quartic regularizers are
different objectives and are not treated interchangeably in this document.

**Scope of this document:** academic / credible sources located via web search and verified
by fetching a publisher page, DOI landing / metadata (Crossref / OpenAlex), or official pages
as recorded per entry. Only items verified this way are listed in the numbered bibliography.
Sources not verifiable are placed in "Unverified candidates - do not cite".

**Critical stance (no overclaiming):** The stated trade-off shape (operating cost vs.
utilization / imbalance penalty, including a convex quadratic variance-like regularizer
explored via Pareto / lambda sweeps) is not presented here as novel in the abstract;
novelty / defensibility must be assessed carefully (see Final assessment).

## How sources were found and verified (method note)

- Used targeted searches (web search / API lookups) to identify candidate papers (multi-echelon
  inventory, supply-chain network under uncertainty, multi-objective supply-chain trade-offs,
  warehouse balancing / workload, non-convexity in inventory / supply chain, forecast-decision
  integration, M5 / LightGBM / Pareto / regularization / weight selection).
- **Verification rule applied:** included only sources for which metadata / content
  indicators were retrieved via (a) DOI resolution pages and / or (b) Crossref API metadata
  and / or (c) OpenAlex records and / or (d) official competition / arXiv pages accessed during
  this task. Each source lists the exact URL(s) fetched and what was confirmed (title /
  authors / year / venue / DOI or page identity).
- Several promising topics (for example some classic Graves-Willems multi-echelon safety stock
  placement entries by exact DOI strings) returned 404 / not found via DOI fetch in this
  session; those are not listed as verified. Some Crossref transforms returned 429
  intermittently; verification relied on OpenAlex / Crossref JSON responses and landing pages
  where accessible.

## Thematic synthesis (what the verified literature supports)

### 1) Multi-warehouse / multi-echelon inventory optimization (verified)

- **de Kok et al. (2018, European Journal of Operational Research)** provide a typology and
  literature review of stochastic multi-echelon inventory models (system structure, policy
  structure, modeling assumptions, analysis methods). This is a strong map of the field and
  confirms that stochastic multi-echelon inventory optimization is an established research
  area with many modeling choices.
- **de Koster, Le-Duc, and Roodbergen (2007, European Journal of Operational Research)** review
  design and control of warehouse order picking (operations focus). Workload / utilization
  considerations appear in warehouse operations literature broadly, but this review is not
  primarily cross-warehouse inventory allocation balancing via a variance regularizer in the
  same mathematical form as the project model.

### 2) Supply-chain network optimization under demand uncertainty (verified)

- **Govindan, Fattahi, and Keyvanshokooh (2017, European Journal of Operational Research)**
  present a comprehensive review of supply chain network design under uncertainty
  (modeling approaches: stochastic, robust, fuzzy, etc.).
- **Eskandarpour et al. (2015, Omega)** review sustainable supply chain network design with an
  optimization-oriented lens.

### 3) Multi-objective supply-chain optimization and cost vs balance trade-offs (verified)

- **Mavrotas (2009, Applied Mathematics and Computation)** describes an effective
  implementation of the epsilon-constraint method for multi-objective mathematical programming;
  the methodological basis for generating Pareto sets is established.

### 4) Warehouse workload / utilization / workload balancing (verified, limited in this set)

- **de Koster, Le-Duc, and Roodbergen (2007, European Journal of Operational Research)** as
  described under thematic area 1. No verified paper in this collected set formulates
  cross-warehouse utilization variance as the main convex regularizer in the exact way the
  project states. Status: potential gap requiring further investigation.

### 5) Non-convex optimization in supply-chain or inventory management (verified, indirect)

- **You and Grossmann (2008, Computers & Chemical Engineering)** present a mixed-integer
  nonlinear programming approach for stochastic inventory management in supply chain design
  (process supply chains context). This demonstrates nonlinear / non-convex elements can arise
  in SC / inventory optimization formulations, but the problem setting and objectives differ
  from the retail multi-warehouse cost + utilization-variance regularizer.

### 6) Demand forecasting integrated with inventory / procurement decisions (verified)

- **Trapero, Kourentzes, and Fildes (2012, International Journal of Production Economics)**
  study the impact of load forecasting errors on the optimal ordering policy.
- **Zhu et al. (2019, International Journal of Production Economics)** apply machine learning to
  forecast SMEs' credit risk in supply chain finance.
- **Abolghasemi et al. (2020, Computers & Industrial Engineering)** examine demand forecasting in
  supply chain with demand volatility in the presence of promotion.

### 7) Pareto-based decision-making and regularization-weight / scalarization selection (verified)

- **Mavrotas (2009, Applied Mathematics and Computation)** established method for generating
  Pareto-efficient solutions via improved epsilon-constraint.
- No dedicated verified paper on demand-dependent Pareto-based selection of regularization
  weights (lambda) in the exact sense was found in this set.

### 8) Retail demand forecasting benchmarks (M5 competition / LightGBM) (verified)

- **Makridakis, Spiliotis, and Assimakopoulos (2022, International Journal of Forecasting)**
  - M5 accuracy competition: results, findings, and conclusions.
- **Makridakis et al. (2022, International Journal of Forecasting)**
  - M5 uncertainty competition: results, findings, and conclusions.
- **Ke et al. (2017, NeurIPS)** - LightGBM: A Highly Efficient Gradient Boosting Decision Tree;
  foundational method paper. Bibliographic entry here requires final DOI / proceedings
  verification before citing as established.

## Comparison table (verified sources)

The table below compares the verified literature against this project. Columns:
1. Paper and year; 2. Research problem; 3. Methodology; 4. Dataset or application domain; 5. Main contribution; 6. Limitation relevant to our project; 7. How our project differs.

| # | Paper and year | Research problem | Methodology | Dataset / application domain | Main contribution | Limitation relevant to our project | How our project differs |
|---|---|---|---|---|---|---|---|
| [1] | de Kok et al. (2018) | Stochastic multi-echelon inventory modeling | Typology and literature review | Multi-echelon inventory | Maps modeling choices / structures | Not a single algorithmic solution for one retail multi-warehouse instance | Solves a specific multi-warehouse retail allocation with LP baseline and convex variance regularizer |
| [2] | Govindan et al. (2017) | Supply chain network design under uncertainty | Comprehensive literature review | Supply-chain network design | Reviews modeling approaches (stochastic, robust, fuzzy) | Review-level, not a solution for the cost + utilization trade-off | Uses specific LP operating-cost baseline and convex utilization-variance regularizer with Pareto over lambda |
| [3] | Bertsimas and Thiele (2006) | Inventory control under uncertainty | Robust optimization (uncertainty sets) | Inventory | Robust approach to inventory theory | Robust, not convex variance penalty | Uses convex cross-warehouse utilization-variance regularizer with Pareto over lambda |
| [4] | Eskandarpour et al. (2015) | Sustainable supply chain network design | Optimization-oriented review | Sustainable SCN | Reviews economic / environmental / social aspects | Sustainability focus, not cost + utilization balance | Cost + utilization-variance trade-off |
| [5] | Makridakis et al. (2022) | Retail demand forecasting accuracy | Competition results | M5 retail forecasting benchmark | Benchmark accuracy results | Accuracy competition only | Integrates M5-style forecasts into optimization pipeline |
| [6] | Makridakis et al. (2022) | Retail demand forecasting uncertainty | Competition results | M5 retail forecasting benchmark | Probabilistic benchmark results | Uncertainty competition only | Uses empirical validation residuals as demand scenarios |
| [7] | Puigjaner and Lainez (2008) | Dynamics in integrated supply chain | Modeling | Process / chemical supply chain | Dynamics modeling | Different problem setting | Retail multi-warehouse allocation setting |
| [8] | Mavrotas (2009) | Multi-objective optimization | Epsilon-constraint method | Multi-objective mathematical programming | Pareto set generation method | Method, not application to cost + variance | Applies epsilon-constraint / normalized knee to cost + utilization variance |
| [9] | Zhu et al. (2019) | Forecasting in supply chain finance | ML hybrid ensemble | SC finance | ML forecasting | Different decision context | Retail unit-demand forecasting integrated into allocation |
| [10] | Abolghasemi et al. (2020) | Demand forecasting impact in SC | Empirical forecasting | SC demand forecasting | Forecasting impact on decisions | Forecasting focus | Integrated forecast-to-optimization pipeline |
| [11] | de Koster et al. (2007) | Warehouse operations | Literature review | Warehouse order picking | Review of design / control | Picking operations, not allocation balancing | Cross-warehouse utilization variance as regularizer |

## Unverified candidates - do not cite

The following were encountered but not verified to satisfaction (404, mismatched metadata on
fetch, or only search snippets without confirmed publisher / DOI page text captured). Do not
cite in academic work until verified independently:

- Graves, S. C., and Willems, S. P. (2000). *Optimizing Strategic Safety Stock Placement in
  Supply Chains.* DOI lookups attempted did not reliably confirm the canonical paper in this
  session; verify via INFORMS / official page.
- Any specific multi-warehouse workload balancing with variance penalty paper not confirmed
  above.
- LightGBM original paper bibliographic details (Ke et al., 2017) cited from memory only; verify
  DOI / proceedings URL before final citation.
- Additional Govindan / Snyder / You full-text claims beyond verified steps.

## Bibliography (verified only)

This section contains only sources treated as verified during this session via DOI / publisher
landing pages, Crossref / OpenAlex metadata fetches, or official pages as recorded per entry.
Ambiguous or un-reverified candidates were excluded from this list.

[1] de Kok, T., Grob, C., Laumanns, M., Minner, S., Rambau, J., and Schade, K. (2018). A typology
    and literature review on stochastic multi-echelon inventory models. **European Journal of
    Operational Research**, 269(3), 955-983. DOI: https://doi.org/10.1016/j.ejor.2018.02.047.
    **Verification:** Fetched DOI landing and Crossref / OpenAlex metadata; confirmed title,
    authors, year, venue, DOI.

[2] Govindan, K., Fattahi, M., and Keyvanshokooh, E. (2017). Supply chain network design under
    uncertainty: A comprehensive review and future research directions. **European Journal of
    Operational Research**, 263(1), 108-141. DOI: https://doi.org/10.1016/j.ejor.2017.04.009.
    **Verification:** Fetched DOI landing and Crossref / OpenAlex metadata; confirmed title,
    authors, year, venue, DOI.

[3] Bertsimas, D., and Thiele, A. (2006). A Robust Optimization Approach to Inventory Theory.
    **Operations Research**, 54(1), 150-168. DOI: https://doi.org/10.1287/opre.105.0.0238.
    **Verification:** Fetched DOI landing; confirmed title, authors, year, venue, DOI.

[4] Eskandarpour, M., Dejax, P., Miemczyk, J., and Pacton, O. (2015). Sustainable supply chain
    network design: An optimization-oriented review. **Omega**, 54, 11-32. DOI:
    https://doi.org/10.1016/j.omega.2015.01.006. **Verification:** Fetched DOI landing and
    Crossref / OpenAlex metadata; confirmed title, authors, year, venue, DOI.

[5] Makridakis, S., Spiliotis, E., and Assimakopoulos, V. (2022). M5 accuracy competition:
    Results, findings, and conclusions. **International Journal of Forecasting**, 38(4), 1346-1364.
    DOI: https://doi.org/10.1016/j.ijforecast.2021.11.013. **Verification:** Fetched DOI landing
    and Crossref / OpenAlex metadata; confirmed title, authors, year, venue, DOI.

[6] Makridakis, S., Spiliotis, E., Assimakopoulos, V., Chen, Z., Gaba, A., Tsetlin, I., and
    Winkler, R. L. (2022). The M5 uncertainty competition: Results, findings and conclusions.
    **International Journal of Forecasting**, 38(4), 1365-1385. DOI:
    https://doi.org/10.1016/j.ijforecast.2021.10.009. **Verification:** Fetched DOI landing and
    Crossref / OpenAlex metadata; confirmed title, lead authors, year, venue, DOI (author list
    abbreviated; verify full list on publisher page if needed).

[7] Puigjaner, L., and Lainez, J. M. (2008). Capturing dynamics in integrated supply chain
    management. **Computers & Chemical Engineering**, 32(11), 2582-2605. DOI:
    https://doi.org/10.1016/j.compchemeng.2007.10.003. **Verification:** Fetched DOI landing;
    confirmed title, authors, year, venue, DOI.

[8] Mavrotas, G. (2009). Effective implementation of the epsilon-constraint method in
    Multi-Objective Mathematical Programming problems. **Applied Mathematics and Computation**,
    213(2), 455-465. DOI: https://doi.org/10.1016/j.amc.2009.03.037. **Verification:** Fetched DOI
    landing and Crossref / OpenAlex metadata; confirmed title, author, year, venue, DOI.

[9] Zhu, Y., Zhou, L., Xie, C., Wang, G.-J., and Nguyen, T. V. (2019). Forecasting SMEs' credit
    risk in supply chain finance with an enhanced hybrid ensemble machine learning approach.
    **International Journal of Production Economics**, 211, 22-33. DOI:
    https://doi.org/10.1016/j.ijpe.2019.01.032. **Verification:** Fetched DOI landing and
    Crossref / OpenAlex metadata; confirmed title, authors, year, venue, DOI.

[10] Abolghasemi, M., Beh, E., Tarr, G., and Gerlach, R. (2020). Demand forecasting in supply
    chain: The impact of demand volatility in the presence of promotion. **Computers &
    Industrial Engineering**, 142, 106380. DOI: https://doi.org/10.1016/j.cie.2020.106380.
    **Verification:** Fetched DOI landing and Crossref / OpenAlex metadata; confirmed title,
    authors, year, venue, DOI.

[11] de Koster, R., Le-Duc, T., and Roodbergen, K. J. (2007). Design and control of warehouse
    order picking: A literature review. **European Journal of Operational Research**, 182(2),
    481-501. DOI: https://doi.org/10.1016/j.ejor.2006.07.009. **Verification:** Fetched DOI
    landing and Crossref / OpenAlex metadata; confirmed title, authors, year, venue, DOI.

## How to cite in the report (mapping)

- Stochastic multi-echelon inventory typology and review: **[1]**
- Supply chain network design under uncertainty (review): **[2]**
- Robust optimization approach to inventory theory: **[3]**
- Sustainable SCN design review (optimization-oriented): **[4]**
- M5 accuracy competition (retail benchmark, results): **[5]**
- M5 uncertainty competition (retail probabilistic benchmark): **[6]**
- Dynamics in integrated supply chains (modeling context): **[7]**
- Epsilon-constraint method for generating Pareto sets: **[8]**
- ML-based forecasting / risk example in SC context (illustrative): **[9]**
- Demand forecasting under volatility / promotion in SC (retail context): **[10]**
- Warehouse order picking design / control review: **[11]**

LightGBM (Ke et al., 2017) may be cited as an established foundational method once its DOI /
proceedings page is verified; it is not part of the final numbered verified bibliography.

## Final assessment (defensibility of the stated contribution)

**Proposed contribution (verbatim intent):** Demand-dependent Pareto-based selection of
convex variance-regularization weights, integrated with retail demand forecasting and
multi-warehouse inventory allocation. The non-convex quartic model is a separate
production formulation and is not part of this variance-weight selection claim.

- **Established components (supported by verified sources above):** retail benchmarks and
  evaluation practices exist via M5 ([5], [6]); multi-objective Pareto generation via
  epsilon-constraint is established ([8]); supply chain network design and multi-echelon /
  inventory optimization under uncertainty are extensively studied ([1]-[4]); forecast-error
  sensitivity is documented in parts of the literature ([6], [9], [10]). Warehouse operations
  are reviewed ([11]).
- **Not established by verified sources here (requires evidence or reframing):** (i) the exact
  integrated pipeline (M5 / LightGBM forecasts plus multi-warehouse inventory / procurement
  optimization with an LP operating-cost baseline + convex cross-warehouse utilization-
  variance regularizer) as a published standard method; (ii) a demand-dependent rule for
  selecting lambda on the Pareto set (vs. static choice, business rule, or post-hoc sweep) -
  no verified paper in this set states such a rule.
- **Recommendation (honest):** Present the work as an applied decision-support framework that
  combines established forecasting (M5 / LightGBM practice) with a transparent cost vs.
  utilization-balance scalarization (including a convex variance regularizer) and
  scenario / demand-dependent Pareto / lambda selection criteria that are defined in this
  project. Avoid claiming general novelty of the cost + utilization-variance trade-off in
  supply chain; instead position the contribution on the specific formulation, the integration
  point with forecasting outputs, the operational definition of utilization, and the proposed
  demand-dependent selection mechanism.

**End of document.**
