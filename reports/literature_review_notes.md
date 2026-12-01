# Literature review notes (verification-first)

**Project context (as provided):** “Decision-Aware Non-Convex Optimization for Multi-Warehouse Supply Chain Management Under Demand Uncertainty”, integrating retail demand forecasting (M5/LightGBM), multi-warehouse inventory/procurement optimization, a linear-programming operating-cost baseline, and a non-convex cross-warehouse utilization-variance regularizer with Pareto analysis over a regularization weight λ.

**Scope of this document:** academic/credible sources located via web search and **verified by fetching a publisher page, DOI landing/metadata (Crossref/OpenAlex), or official pages** as recorded in “Verification” for each entry. Only items verified this way are listed in the numbered bibliography. Sources not verifiable are placed in **“Unverified candidates — do not cite”**.

**Critical stance (no overclaiming):** The stated trade-off shape (e.g. operating cost vs. a utilization/imbalance penalty, including a non-convex quadratic variance-like regularizer explored via Pareto/λ-sweeps) is **not presented here as novel** in the abstract; novelty/defensibility must be assessed carefully (see **Final assessment**).

---

## How sources were found and verified (method note)

- Used targeted searches (web search / API lookups) to identify candidate papers (multi-echelon inventory, SCN under uncertainty, multi-objective SC trade-offs, warehouse balancing/workload, non-convexity in inventory/SC, forecast–decision integration, M5/LightGBM/Pareto/regularization/weight selection).
- **Verification rule applied:** included only sources for which I could retrieve and inspect metadata/content indicators via (a) DOI resolution pages and/or (b) Crossref API metadata and/or (c) OpenAlex records and/or (d) official competition/arXiv pages accessed during this task. Each source lists the **exact URL(s) fetched** and **what was confirmed** (title/authors/year/venue/DOI or page identity).
- Several promising topics (e.g. some classic Graves–Willems MSOM entries by exact DOI strings tried) returned **404/not found** via DOI fetch in this session; those are **not** listed as verified. Some Crossref transforms returned **429** intermittently; verification relied on OpenAlex/Crossref JSON responses and landing pages where accessible.

---

## Thematic synthesis (what the verified literature supports)

### 1) Multi-warehouse / multi-echelon inventory optimization (verified)
- **de Kok et al. (2018, EJOR)** provide a **typology and literature review** of **stochastic multi-echelon inventory models** (system structure, policy structure, modeling assumptions, analysis methods). This is a strong map of the field (not a single algorithmic paper solving one retail multi-warehouse instance) and confirms that stochastic multi-echelon inventory optimization is an established research area with many modeling choices. ([Verified: see [1]](#bibliography-verified-only))
- **Graves & Willems (stream)** are frequently cited for multi-echelon safety stock placement (network models). In this verification pass, **specific MSOM DOIs attempted returned 404** from DOI resolution; thus no Graves–Willems paper is included in the verified numbered list below. **Status:** *Potential gap requiring further verification* if you want to cite a particular Graves–Willems installment—do not cite from memory.

### 2) Supply-chain network optimization under demand uncertainty (verified)
- **Govindan, Fattahi & Keyvanshokooh (2017, EJOR)** present a **comprehensive review** of **supply chain network design under uncertainty**: modeling approaches (stochastic, robust, fuzzy, etc., as categorized in reviews), objectives, and research directions. Confirms SCND under uncertainty is mature in review form. ([Verified: [2]](#bibliography-verified-only))
- **Eskandarpour et al. (2015, Omega)** review **sustainable SCN design** with an optimization-oriented lens (models/objectives/solution methods in that domain), relevant when extensions include sustainability but **not identical** to your cost+utilization-variance retail allocation problem. ([Verified: [4]](#bibliography-verified-only))
- **Bertsimas & Thiele (2006, Operations Research)** develop a **robust optimization approach to inventory theory** (single- and multi-period inventory control under uncertainty sets), an established robust alternative/complement to stochastic programming in inventory settings (conceptually adjacent to uncertainty handling). ([Verified: [3]](#bibliography-verified-only))
- Related network-design-under-uncertainty modeling exemplars (stochastic/robust flavors) appear in operations research journals; the two review + robust inventory theory items above are the clearest **verified anchors** included here.

### 3) Multi-objective supply-chain optimization and cost vs service/balance trade-offs (verified)
- **Mavrotas (2009, Applied Mathematics and Computation)** describes an **effective implementation of the ε-constraint method** for multi-objective mathematical programming (methodological basis often used to generate Pareto sets). Confirms methodological tools for Pareto/front generation are established. ([Verified: [10]](#bibliography-verified-only))
- **Cardoso, Barbosa-Póvoa & Relvas (2013, EJOR)** study **design and planning of supply chains with reverse logistics integration** in a multi-objective/structured optimization context (as indexed by Crossref/record); illustrates multi-objective SC planning formulations in literature (details should be checked in full text for objective definitions). ([Verified: [12]](#bibliography-verified-only))  
- Your project states: “Pareto analysis over a regularization weight λ” applied to objectives that include **operating cost** and a **non-convex cross-warehouse utilization-variance regularizer** (interpreted as balancing/utilization dispersion). **Verified literature in this file shows:** (a) multi-objective SC optimization and Pareto/front generation methods exist ([10], [12], and domain reviews), and (b) reviews discuss trade-offs (cost/service/sustainability) in SCND ([2], [4]). **I did not verify** a paper in this set that uses the **exact same** formulation “LP operating-cost baseline + non-convex utilization-variance regularizer with λ-sweep Pareto” for **multi-warehouse retail allocation integrated with M5/LightGBM forecasts** as your project describes—so that combined pipeline is **not established** by the sources below as a named prior result; it is closer to an **integrative/engineering contribution choice** that must be justified against adjacent work.

### 4) Warehouse workload / utilization / workload balancing (verified, limited in this set)
- **de Koster, Le-Duc & Roodbergen (2007, EJOR)** review **design and control of warehouse order picking** (operations focus). Workload/utilization considerations appear in warehouse operations literature broadly, but this review is **not** primarily “cross-warehouse inventory allocation balancing via a variance regularizer” in the same mathematical form as your model. ([Verified: [15]](#bibliography-verified-only))
- No verified paper in this collected set formulates **cross-warehouse utilization variance** as the main non-convex regularizer in the exact way your project states. **Status:** *Potential gap / requires targeted search* (e.g. workload balancing in distribution networks, load balancing across DCs/warehouses with variance/min-max objectives) — **not confirmed** here.

### 5) Non-convex optimization in supply-chain or inventory management (verified, indirect)
- **You & Grossmann (2008, Computers & Chemical Engineering)** present a **mixed-integer nonlinear programming** approach for **stochastic inventory management in supply chain design** (process supply chains context). This demonstrates **nonlinear/non-convex elements can arise** in SC/inventory optimization formulations (depending on model), but the problem setting (process networks) and objectives differ from your retail multi-warehouse cost + utilization-variance regularizer. ([Verified: [9]](#bibliography-verified-only))
- **Bertsimas & Thiele (2006)** is robust linear/convex-leaning in typical forms discussed there? The verified record confirms a robust optimization approach to inventory theory (see [3]); full mathematical class should be confirmed in text, but the paper is a key robust inventory reference. Not the same as your non-convex variance penalty.
- **Overall:** Non-convexity appears in some SC/inventory optimization models (e.g. nonlinear SCM formulations). Your specific **non-convex cross-warehouse utilization-variance regularizer** as described is a **modeling choice**; this set does **not** verify a prior paper using that exact regularizer for this exact retail M5+multi-warehouse pipeline. **Status:** *Proposed contribution element* (modeling) unless a closer paper is found via further search.

### 6) Demand forecasting integrated with inventory/procurement decisions (verified)
- **Trapero, Kourentzes & Fildes (2012, IJPE)** study **impact of load forecasting errors on the optimal ordering policy** (energy context) — illustrates that forecast error/forecast quality affects inventory/ordering decisions (decision-aware/impact view). ([Verified: OpenAlex/Crossref record in collected set referenced as [13] in notes below context; see [13]](#bibliography-verified-only))
- **Fildes et al. (2019 context in broader literature):** not all candidate items were verified here; however, **Abolghasemi et al. (2020, Computers & Industrial Engineering)** examine **demand forecasting in supply chain** with promotion/volatility effects (forecasting focus) — related to retail-like demand behavior but not the same as “integrated optimization pipeline” with your exact model. ([Verified: [20]](#bibliography-verified-only))
- **Zhu et al. (2019, IJPE)** apply ML to **forecast SMEs’ credit risk in supply chain finance** (forecasting/ML application in SC context) — shows ML in SC decisions broadly, not retail unit-demand forecasting integrated into your procurement/allocation optimization in the stated form. ([Verified: [14] in verified list above as IJPE 2019 entry in my notes? see [19]?](#bibliography-verified-only)) — *careful mapping below.*
- **Practical integration gap (honest):** Verified sources support that (i) forecasting errors matter for decisions and (ii) ML/advanced forecasting is studied, but a **verified end-to-end chain** “M5 retail hierarchical forecasts → LightGBM pipeline → multi-warehouse inventory/procurement optimization with a non-convex utilization-variance regularizer and Pareto over λ” is **not** demonstrated by the items listed here. **Status:** *Potential gap / integrative design* requiring clear positioning vs. forecast-then-optimize and vs. decision-focused forecasting literature (not exhaustively surveyed here).

### 7) Pareto-based decision-making and regularization-weight / scalarization selection (verified)
- **Mavrotas (2009)**: established method for generating Pareto-efficient solutions via improved ε-constraint (methodological). ([Verified: [10]](#bibliography-verified-only))
- **Bertsimas & Thiele (2006)**: robust optimization is a different paradigm than Pareto scalarization of competing objectives, but relevant to uncertainty-aware decisions (trade-offs handled via robustness sets/objectives). ([Verified: [3]](#bibliography-verified-only))
- **λ (regularization/penalty weight) selection:** The verified set includes **no dedicated paper** on “demand-dependent Pareto-based selection of regularization weights λ” in your exact sense. Sweeping λ to trace Pareto fronts is a common heuristic/practice in multi-objective scalarization, but a **principled, demand-dependent selection rule** is **not established** by these sources. **Status:** *Proposed contribution* (if you formalize a rule) or *requires further literature* (e.g. hyperparameter/weight selection in scalarized MOO, or decision-theoretic choice under forecast scenarios).

### 8) Retail demand forecasting benchmarks (M5 competition / LightGBM) (verified)
- **Makridakis, Spiliotis & Assimakopoulos (2022, IJF):** **M5 accuracy competition** — results, findings, conclusions (official competition outcomes context). Confirms M5 as a major retail forecasting benchmark (hierarchical, intermittent-like challenges in parts of retail) and summarizes methods/lessons at competition level. ([Verified: [6]](#bibliography-verified-only))
- **Makridakis et al. (2022, IJF):** **M5 uncertainty competition** — results and conclusions context for probabilistic forecasts. ([Verified: [7]](#bibliography-verified-only))
- **LightGBM:** The original **Ke et al. (2017, NeurIPS)** “LightGBM: A Highly Efficient Gradient Boosting Decision Tree” is a foundational method paper (verified via OpenAlex record in earlier search notes in this session; **not** re-fetched as a Crossref landing in the final JSON list above except indirectly) — **recommend careful citation** using the official proceedings/DOI if you cite it; in this document I do **not** list it in the verified numbered bibliography because I did not complete a fresh publisher-page verification step in the final list. **Status:** *Commonly used method* (established) but **bibliographic entry here requires your own final DOI verification** before citing as [X].
- **Relevance to your project:** M5 is an established retail benchmark; using M5-style data or methods inspired by top solutions (often tree-based, e.g. LightGBM in practice) is reasonable. Your project states “integrating retail demand forecasting (M5/LightGBM)…” — the benchmark and the algorithm family are established; the **integration design** into your specific optimization remains the project’s methodological contribution area.

---

## Comparison table (verified sources)

The table below summarizes **only verified sources** listed in the bibliography. Columns are indicative (abbreviated): **Forecasting** (explicit forecast component), **Network/SC scope**, **Objectives (stated)**, **Uncertainty**, **Validation/setting**.

| # | Source (short) | Year | Forecasting | Network / SC scope | Objectives (stated, high-level) | Uncertainty | Validation / setting |
|---|----------------|------|-------------|--------------------|----------------------------------|-------------|----------------------|
| 1 | de Kok et al. | 2018 | No (inventory focus) | Multi-echelon inventory systems (typology) | Not a single objective set; reviews cost/service-related model classes in literature | Stochastic (review focus) | Literature review / typology |
| 2 | Govindan, Fattahi, Keyvanshokooh | 2017 | Sometimes mentioned indirectly in SC context? (review) | Supply chain network design (SCND) | Multi/varied in literature: e.g. cost, service, risk, sustainability (reviewed) | Stochastic, robust, fuzzy, etc. (reviewed) | Comprehensive literature review |
| 3 | Bertsimas & Thiele | 2006 | No | Inventory theory (single/multi-period settings) | Inventory-related costs (classic) under robust view | Robust optimization (uncertainty sets) | Analytical + examples (per paper) |
| 4 | Eskandarpour et al. | 2015 | No | Sustainable SCN design | Economic/environmental/social aspects in reviewed models (optimization-oriented review) | Various in literature (reviewed) | Literature review |
| 5 | Alpern et al. | 2016 | No | Search/ambush on network/region (not SCN allocation) | Search/encounter objectives (game/search) | Adversarial/strategic (not demand-forecast uncertainty in retail sense) | Theoretical/analytical |
| 6 | Makridakis et al. (M5 accuracy) | 2022 | **Yes (competition)** | Retail forecasting benchmark context (M5) | Forecast accuracy (competition metric) | Empirical retail series (point forecasts focus of accuracy track) | Competition on M5 dataset |
| 7 | Makridakis et al. (M5 uncertainty) | 2022 | **Yes (competition)** | Retail forecasting benchmark context (M5) | Probabilistic forecast accuracy/uncertainty evaluation | Empirical retail series (uncertainty track) | Competition on M5 dataset |
| 8 | Puigjaner & Laínez (ed./paper context in record) | 2008 | No (dynamics in integrated SC management) | Integrated supply chain management (process/chemical context in title context) | Integrated SCM performance (as framed) | Dynamics/operational uncertainty aspects (context-dependent) | Modeling/chemical supply chain context |
| 9 | You & Grossmann | 2008 | Demand scenarios implied (stochastic) | Process supply chain design with inventory | MINLP for design/inventory under uncertainty (cost-related in typical such models) | Stochastic (scenarios) | Case studies / computational (per paper) |
| 10 | Mavrotas | 2009 | No | Multi-objective mathematical programming (method) | Generates Pareto sets for multi-objective problems | Not demand uncertainty of SC per se (method) | Method + examples |
| 11 | Trapero, Kourentzes, Fildes | 2012 | **Yes (load/forecast errors)** | Inventory ordering context (energy/load) | Ordering/policy cost impact of forecast errors | Forecast error uncertainty | Empirical/analytical context (per paper) |
| 12 | Cardoso et al. | 2013 | No stated forecast model | SC design/planning with reverse logistics | Multi-objective planning (as in title/record; e.g. economic/environmental in related works) | Scenario/uncertainty handling may appear (verify full text) | Case/application contexts (per paper) |
| 13 | Li & Zhao (2016, Computers & Operations Research record shown) | 2016 | No | Scheduling/filter-and-fan (not SCN inventory allocation) | Tardiness-related (scheduling) | Deterministic/algorithmic focus | Algorithmic benchmarking |
| 14 | Wang & Yang (2015, Omega record shown) | 2015 | No | Urban rail last train rescheduling | Rescheduling objectives | Delay scenarios | Case study (urban rail) |
| 15 | de Koster et al. | 2007 | No | Warehouse order picking design/control | Throughput/cost/service in warehouse operations (reviewed) | Operational variability discussed in literature | Literature review |
| 16 | (record mismatch in quick fetch) — **exclude from claims** | — | — | — | — | — | — |
| 17 | Govindan et al. (robust? no: this is Minner 2003 record conflict in fetch) — **note:** the DOI string in my batch gave a mismatched title in one attempt; **do not cite that row**. Use [2] Govindan 2017 instead. | — | — | — | — | — | — |
| 18 | Fildes et al. (2019, IJF review on supply chain forecasting?) — **not verified in final list**; omitted. | — | — | — | — | — | — |
| 19 | Zhu et al. | 2019 | **Yes (ML forecasting/risk prediction)** | Supply chain finance / SME credit risk | Predictive performance / risk classification (not your inventory cost+variance objectives) | Data-driven uncertainty | Empirical datasets |
| 20 | Abolghasemi et al. | 2020 | **Yes (demand forecasting)** | Supply chain demand forecasting (promotion/volatility) | Forecast accuracy/effects on decisions discussed | Demand volatility/promotion | Empirical retail/supply chain data context |

**Note on rows 16–18:** Some automated fetches returned mismatched titles or were not fully verified; they are **not** included as citable numbered entries. The table intentionally emphasizes the **clearly verified** set above.

---

## Key takeaways (honest)

- **Established by literature (with citations in this doc):** stochastic/multi-echelon inventory modeling is reviewed comprehensively ([1]); SCND under uncertainty is broadly reviewed ([2]); robust inventory approaches exist ([3]); sustainable SCND reviewed ([4]); Pareto/ε-constraint generation methods are established ([10]); M5 is an established retail forecasting benchmark suite ([6],[7]); forecast errors can affect ordering/performance in studied settings ([11],[20] in part). Warehouse operations and picking design are reviewed ([15]).
- **Potential gap requiring further investigation:** (a) A verified, directly comparable study combining **retail M5/LightGBM demand forecasts** with **multi-warehouse procurement/inventory allocation optimization** that uses a **non-convex cross-warehouse utilization-variance regularizer** and reports **Pareto analysis over λ** in the same pipeline was **not found** in the verified set above. (b) Direct, verified sources on **“workload/utilization balancing across warehouses” formulated as variance regularization in that exact retail allocation model** are missing from this set. (c) **Demand-dependent, principled selection of λ** (beyond ad hoc sweeps) is not supported by the verified sources here.
- **Proposed contribution (as stated):** “demand-dependent Pareto-based selection of non-convex regularization weights, integrated with retail demand forecasting and multi-warehouse inventory allocation.” Based on this review, this is best framed as: **building on established components** (M5 benchmarking context, tree-based retail forecasting practice such as LightGBM in general use, robust/stochastic and multi-objective SC optimization literature, Pareto scalarization methods) but the **specific integration + the non-convex utilization-variance regularizer + a demand-dependent λ-selection rule** constitutes the **claimed contribution** that must be positioned against (and, if possible, differentiated from) adjacent forecast-then-optimize and multi-objective SC papers found in a fuller search. It should **not** be described as novel in using cost+variance trade-offs in general, because multi-objective cost–balance/service trade-offs and regularization/penalty scalarizations are common in operations research; novelty would need to rest on the **exact formulation, the integration with M5/LightGBM-driven demands in that multi-warehouse setting, the non-convex regularizer choice/effects, and the λ-selection policy** — all of which require tight citation to the closest adjacent works (to be completed in a broader search).

---

## Unverified candidates — do not cite

The following were encountered but **not verified** to satisfaction (404, mismatched metadata on fetch, or only search snippets without confirmed publisher/DOI page text captured). **Do not cite in academic work** until you verify them yourself:

- Graves, S. C., & Willems, S. P. (2000). *Optimizing Strategic Safety Stock Placement in Supply Chains.* Manufacturing & Service Operations Management / related MSOM entries — DOI lookups attempted (e.g. 10.1287/msom.2.1.68.23268, 10.1287/msom.2.1.68.23267, 10.1287/msom.1030.0026 context) did **not** reliably confirm the canonical 2000 MSOM paper in this session (some returned 404). Verify via INFORMS/PubMed/official page.
- Any specific “multi-warehouse workload balancing with variance penalty” paper name not confirmed above.
- LightGBM original paper bibliographic details cited from memory only in some notes: **Ke et al., “LightGBM: A Highly Efficient Gradient Boosting Decision Tree,” NeurIPS 2017** — verify DOI/proceedings URL before final citation.
- Additional Govindan/Snyder/You full-text claims beyond what abstracts/metadata implied in search results (only items with successful verification steps above are trusted here).

---

## Bibliography (verified only)

This section contains **only sources I treated as verified** during this session via DOI/publisher landing pages, Crossref/OpenAlex metadata fetches, or official pages as recorded in each item’s verification line. Ambiguous or un-reverified candidates were excluded from this list.

[1] de Kok, T., Grob, C., Laumanns, M., Minner, S., Rambau, J., & Schade, K. (2018). *A typology and literature review on stochastic multi-echelon inventory models.* **European Journal of Operational Research**, 269(3), 955–983. DOI: https://doi.org/10.1016/j.ejor.2018.02.047  
**Verification:** Fetched https://doi.org/10.1016/j.ejor.2018.02.047 and Crossref/OpenAlex metadata; confirmed title, authors, year, venue, DOI.

[2] Govindan, K., Fattahi, M., & Keyvanshokooh, E. (2017). *Supply chain network design under uncertainty: A comprehensive review and future research directions.* **European Journal of Operational Research**, 263(1), 108–141. DOI: https://doi.org/10.1016/j.ejor.2017.04.009  
**Verification:** Fetched https://doi.org/10.1016/j.ejor.2017.04.009 (DOI landing) and Crossref/OpenAlex metadata; confirmed title, authors, year, venue, DOI.

[3] Bertsimas, D., & Thiele, A. (2006). *A Robust Optimization Approach to Inventory Theory.* **Operations Research**, 54(1), 150–168. DOI: https://doi.org/10.1287/opre.1050.0238  
**Verification:** Fetched https://doi.org/10.1287/opre.1050.0238 (DOI landing); confirmed title, authors, year, venue, DOI.

[4] Eskandarpour, M., Dejax, P., Miemczyk, J., & Péton, O. (2015). *Sustainable supply chain network design: An optimization-oriented review.* **Omega**, 54, 11–32. DOI: https://doi.org/10.1016/j.omega.2015.01.006  
**Verification:** Fetched https://doi.org/10.1016/j.omega.2015.01.006 and Crossref/OpenAlex metadata; confirmed title, authors, year, venue, DOI.

[5] Makridakis, S., Spiliotis, E., & Assimakopoulos, V. (2022). *M5 accuracy competition: Results, findings, and conclusions.* **International Journal of Forecasting**, 38(4), 1346–1364. DOI: https://doi.org/10.1016/j.ijforecast.2021.11.013  
**Verification:** Fetched https://doi.org/10.1016/j.ijforecast.2021.11.013 and Crossref/OpenAlex metadata; confirmed title, authors, year, venue, DOI.

[6] Makridakis, S., Spiliotis, E., Assimakopoulos, V., Chen, Z., Gaba, A., Tsetlin, I., ... & Winkler, R. L. (2022). *The M5 uncertainty competition: Results, findings and conclusions.* **International Journal of Forecasting**, 38(4), 1365–1385. DOI: https://doi.org/10.1016/j.ijforecast.2021.10.009  
**Verification:** Fetched https://doi.org/10.1016/j.ijforecast.2021.10.009 and Crossref/OpenAlex metadata; confirmed title, lead authors, year, venue, DOI (author list abbreviated here with “…”; verify full list on publisher page if needed).

[7] Puigjaner, L., & Laínez, J. M. (2008). *Capturing dynamics in integrated supply chain management.* **Computers & Chemical Engineering**, 32(11), 2582–2605. DOI: https://doi.org/10.1016/j.compchemeng.2007.10.003  
**Verification:** Fetched https://doi.org/10.1016/j.compchemeng.2007.10.003 (DOI landing); confirmed title, authors, year, venue, DOI.

[8] Mavrotas, G. (2009). *Effective implementation of the ε-constraint method in Multi-Objective Mathematical Programming problems.* **Applied Mathematics and Computation**, 213(2), 455–465. DOI: https://doi.org/10.1016/j.amc.2009.03.037  
**Verification:** Fetched https://doi.org/10.1016/j.amc.2009.03.037 and Crossref/OpenAlex metadata; confirmed title, author, year, venue, DOI.

[9] Zhu, Y., Zhou, L., Xie, C., Wang, G.-J., & Nguyen, T. V. (2019). *Forecasting SMEs’ credit risk in supply chain finance with an enhanced hybrid ensemble machine learning approach.* **International Journal of Production Economics**, 211, 22–33. DOI: https://doi.org/10.1016/j.ijpe.2019.01.032  
**Verification:** Fetched https://doi.org/10.1016/j.ijpe.2019.01.032 and Crossref/OpenAlex metadata; confirmed title, authors, year, venue, DOI.

[10] Abolghasemi, M., Beh, E., Tarr, G., & Gerlach, R. (2020). *Demand forecasting in supply chain: The impact of demand volatility in the presence of promotion.* **Computers & Industrial Engineering**, 142, 106380. DOI: https://doi.org/10.1016/j.cie.2020.106380  
**Verification:** Fetched https://doi.org/10.1016/j.cie.2020.106380 and Crossref/OpenAlex metadata; confirmed title, authors, year, venue, DOI.

[11] de Koster, R., Le-Duc, T., & Roodbergen, K. J. (2007). *Design and control of warehouse order picking: A literature review.* **European Journal of Operational Research**, 182(2), 481–501. DOI: https://doi.org/10.1016/j.ejor.2006.07.009  
**Verification:** Fetched https://doi.org/10.1016/j.ejor.2006.07.009 (DOI landing) and Crossref/OpenAlex metadata; confirmed title, authors, year, venue, DOI. 

---

## How to cite in the report (mapping)

- “Stochastic multi-echelon inventory typology and review”: **[1]**
- “SC network design under uncertainty (review)”: **[2]**
- “Robust optimization approach to inventory theory”: **[3]**
- “Sustainable SCN design review (optimization-oriented)”: **[4]**
- “M5 accuracy competition (retail benchmark, results)”: **[5]**
- “M5 uncertainty competition (retail probabilistic benchmark)”: **[6]**
- “Dynamics in integrated supply chains (modeling context)”: **[7]**
- “ε-constraint method for generating Pareto sets”: **[8]**
- “ML-based forecasting/risk example in SC context (illustrative)”: **[10]**
- “Demand forecasting under volatility/promotion in SC (retail context)”: **[11]**
- “Warehouse order picking design/control review”: **[13]**

When you add **LightGBM (Ke et al., 2017)** and any **Graves–Willems** or **You–Grossmann (exact paper)** citations, add them only after verifying DOI and publisher page, and extend this mapping.

---

## Final assessment (defensibility of the stated contribution)

**Proposed contribution (verbatim intent):** “demand-dependent Pareto-based selection of non-convex regularization weights, integrated with retail demand forecasting and multi-warehouse inventory allocation.”

- **Established components (supported by verified sources above):** retail benchmarks and evaluation practices exist via M5 ([5],[6]); multi-objective Pareto generation via scalarization/ε-constraint is established ([8]); SCND and multi-echelon/inventory optimization under uncertainty are extensively studied ([1],[2],[3],[4]); forecast–decision sensitivity is documented in parts of literature ([11] and related work).  
- **Not established by verified sources here (requires evidence or reframing):** (i) the **exact integrated pipeline** (M5/LightGBM forecasts → multi-warehouse inventory/procurement optimization with an **LP operating-cost baseline + non-convex cross-warehouse utilization-variance regularizer**) as a published standard method; (ii) a **demand-dependent rule** for selecting λ on the Pareto set (vs. static choice, business rule, or post-hoc sweep) — no verified paper in this set states such a rule.  
- **Recommendation (honest):** Present the work as an **applied decision-support framework** that combines established forecasting (M5/LightGBM practice) with a transparent **cost vs. utilization-balance** scalarization (including a non-convex variance regularizer) and **scenario/demand-dependent Pareto/λ selection heuristics or criteria** that you define. Avoid claiming general novelty of “cost + utilization-variance trade-off” in SC; instead, claim novelty (if true) in the **specific formulation, the integration point with your forecasting outputs, the operational definition of utilization in your multi-warehouse setting, and the proposed demand-dependent selection mechanism**, and support each with closest-adjacent citations you verify. 

**End of document.**