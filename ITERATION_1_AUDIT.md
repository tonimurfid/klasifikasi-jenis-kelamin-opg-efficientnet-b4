# Iteration 1 — Scientific Audit Before Revision

## Reconstructed research

Problem: sex estimation from dental evidence is relevant to forensic human identification, while panoramic radiographs contain broad dentomaxillofacial information. Deep learning can classify sex from panoramic radiographs, but reported performance is dependent on cohort, age, image resolution, acquisition setting, and model/data design.

Existing evidence: Franco et al. (2022) reported transfer-learning CNN performance on 4,003 panoramic radiographs from subjects aged 6–22.9 years, with lower performance for training from scratch. Ciconelle et al. (2023) evaluated 207,946 radiographs from 15 clinical centers and four devices in São Paulo; the abstract reports 95.02% accuracy for a CNN and above 96% for ResNet in subjects older than 16, while image resolution, age, sex, and dentition affected performance. Hougaz et al. (2023) directly compared EfficientNetV2-Large and EfficientNet-B0 on a large public dataset and found a lighter model with nearly similar F1 to the larger model. Park et al. (2024) used a balanced South Korean dataset and a multi-task network with an EfficientNet-B3 backbone. These studies weaken architecture-only novelty.

Scientific gap candidate: the defensible gap is not “EfficientNet-B4 has not been used.” It is the limited evidence about how a panoramic-radiograph sex-classification model behaves when transferred between two independently acquired dental cohorts, especially when site, device, protocol, image quality, age distribution, and population composition are treated as possible explanations rather than assumed to be ethnicity effects. The gap must be stated as a local empirical evaluation gap, not as proof that no prior cross-population study exists.

Research question implied by the gap: under a patient-level, leakage-controlled protocol, how does a CNN sex classifier trained and evaluated within each cohort compare with the same classifier tested on the other cohort, and what patterns of error and saliency accompany the performance change?

Experimental design: internal UB, internal IIUM, UB→IIUM, and IIUM→UB, with the same preprocessing and model-selection rules. The external directions are cross-dataset/cross-cohort evaluations. “Cross-population” can be used only as a cautious contextual description if individual ethnicity and acquisition metadata are available; it must not be interpreted as an ethnic effect.

## Problems found

### CRITICAL

1. The praproposal specifies an image-level 70:15:15 stratified split without confirming patient identifiers or repeated images. If a patient has multiple OPGs, this can invalidate performance estimates through subject leakage. The proposal must make patient-level grouping a prerequisite, not an optional detail.
2. The planned cross-cohort comparison cannot isolate population/ethnicity effects from site, scanner, acquisition, image quality, preprocessing, age distribution, and selection effects. Any wording implying causal population or ethnic differences would invalidate the interpretation.

### MAJOR

1. The original RQs ask how EfficientNet-B4 is applied, its performance, and which region contributes. They do not express a sufficiently focused analytical question and do not directly answer the supervisor’s concern.
2. The original novelty is architecture-centric. EfficientNet-family models have already appeared in related panoramic sex/age work, including EfficientNetV2-Large/B0 (Hougaz et al., 2023) and EfficientNet-B3 in ForensicNet (Park et al., 2024).
3. The draft overstates Grad-CAM as a transparent clinical foundation. Grad-CAM is exploratory saliency visualization; it does not prove anatomical use, causality, or clinical validity.
4. The draft inherits an inaccurate or overbroad use of related studies: Franco et al. (2022) is not an adult-only cohort, Ciconelle et al. (2023) is not simply a “ResNet study with 96% accuracy,” and Lukacs and Kuswandari (2022) concerns deciduous Malay teeth rather than adult OPG.
5. The proposal does not yet define what constitutes a fair comparison between internal and cross-dataset performance, how uncertainty will be estimated, or whether external test data will be kept out of model selection.

### MODERATE

1. The exact dataset unit, patient count, image count, age/sex balance, missing labels, duplicate status, device metadata, and ethics permissions remain unspecified.
2. EfficientNet-B4 is justified generically by compound scaling and input resolution, not by a research need. It should be framed as the prespecified architecture under investigation, benchmarked against an established CNN, not as an expected winner.
3. The metric list is broader than necessary and lacks a primary metric and an explicit strategy for confidence intervals.
4. The background reaches EfficientNet before establishing generalization as the scientific problem.
5. The draft lacks a verified reference list in the working Markdown and contains no explicit evidence hierarchy.

### MINOR

1. “Gender” should be replaced with “sex” or “jenis kelamin biologis” when referring to the label.
2. “Determinasi” and “menentukan” should be softened to “estimasi” because the model predicts a recorded label and is not a definitive forensic determination.
3. The title is longer than necessary and currently hides the analytical focus.

## Candidate titles evaluated

1. **Evaluasi Generalisasi Lintas Cohort Model CNN untuk Estimasi Jenis Kelamin Biologis dari Radiograf Panoramik Gigi Dewasa** — strongest scientific framing; architecture is secondary and the cross-cohort question is explicit.
2. **Evaluasi Lintas Dataset EfficientNet-B4 untuk Estimasi Jenis Kelamin Biologis dari Radiograf Panoramik Gigi Dewasa** — concise and preserves the requested model, but still architecture-forward.
3. **Analisis Performa EfficientNet-B4 pada Estimasi Jenis Kelamin Biologis dari Radiograf Panoramik Gigi Dewasa: Evaluasi Internal dan Lintas Cohort** — clear, but somewhat long.
4. **Perbandingan Performa Internal dan Lintas Cohort pada Klasifikasi Jenis Kelamin Biologis dari Radiograf Panoramik Gigi Dewasa** — strongest if the baseline is retained, but does not name the main model.

Recommended working title: **Evaluasi Lintas Cohort EfficientNet-B4 untuk Estimasi Jenis Kelamin Biologis dari Radiograf Panoramik Gigi Dewasa**. “Cohort” is safer than “ethnic” and can be changed to “cross-dataset” if metadata show that cohort/site is the only defensible distinction.

## Traceability proposal

Gap: limited evidence on performance transfer between the two independent UB–IIUM OPG cohorts under leakage-controlled evaluation.

RQ1: What is the within-cohort performance of EfficientNet-B4 and ResNet-50 under patient-level splitting? Experiment: internal UB and internal IIUM. Metrics: balanced accuracy, AUROC, sensitivity, specificity, F1, and confidence intervals.

RQ2: How much does performance change when each model is applied to the other cohort without retraining or test-set tuning? Experiment: UB→IIUM and IIUM→UB. Metrics: the same metrics plus internal-to-external performance difference, interpreted as an observed transfer gap, not a causal population effect.

RQ3: Which data/domain characteristics and failure patterns are compatible with the observed transfer gap? Experiment: subgroup/error analysis using available age, sex, image-quality, device, and site metadata. Metrics: subgroup performance and error distribution; only available/adequate metadata are used.

RQ4: What salient-region patterns appear in correct and incorrect predictions across cohorts? Experiment: Grad-CAM qualitative inspection on prespecified samples or sampling rule. Interpretation: exploratory saliency and failure analysis, not anatomical proof.

## Reviewer verdict before revision

The current proposal is feasible as a bachelor-level analytical study, but its central question is not yet sharp enough and its original novelty claim is too dependent on EfficientNet-B4. The revision should retain the sex-classification task while moving the center of gravity to controlled cross-cohort evaluation. The most important unresolved blocker is whether patient identifiers and acquisition metadata exist; this must remain explicitly marked for confirmation.
