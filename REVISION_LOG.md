# Iteration 1

## Scientific Problems Found

- [CRITICAL] The praproposal’s image-level 70:15:15 split is unsafe until patient-level grouping and duplicate status are verified.
- [CRITICAL] UB versus IIUM cannot isolate an ethnic effect from site, device, protocol, image quality, age distribution, and selection effects.
- [MAJOR] The original rumusan masalah is implementation-centric and does not express the analytical focus requested by the supervisor.
- [MAJOR] EfficientNet-B4-only novelty is not defensible after finding related EfficientNet-family sex/age studies.
- [MAJOR] Grad-CAM was overclaimed as providing clinical transparency and anatomical proof.
- [MAJOR] Several related-work descriptions were too broad or factually imprecise.
- [MODERATE] The proposal lacked a primary metric, uncertainty plan, explicit holdout rule, and verified reference list.

## Literature Investigated

- Ciconelle et al. (2023), *Journal of Forensic Sciences*, DOI 10.1111/1556-4029.15376: 207,946 panoramic radiographs, 15 São Paulo centers, four devices; accuracy differed by model, age, sex, dentition, and image resolution.
- Franco et al. (2022), *Scientific Reports*, DOI 10.1038/s41598-022-21294-1: 4,003 radiographs, ages 6–22.9; transfer learning outperformed training from scratch, with age-dependent performance.
- Hougaz et al. (2023), SBCAS, DOI 10.5753/sbcas.2023.229563: EfficientNetV2-Large versus EfficientNet-B0; B0 had nearly similar F1 with a much lighter architecture.
- Park et al. (2024), *International Journal of Legal Medicine*, DOI 10.1007/s00414-024-03204-4: balanced South Korean cohort, 13,200 images, multi-task ForensicNet with EfficientNet-B3 backbone; related evidence that cohort design and balancing matter.
- Heng et al. (2022), DOI 10.2147/RRFMS.S334796: review framing sex estimation as one component of forensic identification and noting limitations of conventional approaches.
- Khamis et al. (2014), DOI 10.1016/j.forsciint.2013.09.019: Malaysian odontometric sex variation in 400 young adults; useful for population-specific biological context, not evidence for CNN or OPG generalization.
- Lukacs and Kuswandari (2022), DOI 10.1016/j.archoralbio.2022.105481: Malay deciduous tooth dimensions; indirect context only and not evidence about adult OPG.
- Selvaraju et al. (2017), DOI 10.1109/ICCV.2017.74: foundational Grad-CAM method.
- RSNA external-validation evidence and recent dataset-shift reviews: external validation is uncommon in medical imaging AI and performance can shift with acquisition/domain differences; used to justify terminology and limitation, not to claim dental-specific prevalence.

## Changes Made

Iteration 1 audit completed before editing. Revision of the working proposal follows the audit and will move the primary focus from architecture application to controlled cross-cohort generalization.

## Claims Removed or Softened

- Removed the claim that EfficientNet-B4 is novel or expected to be superior.
- Softened “determinasi” to “estimasi” and “transparent clinical foundation” to exploratory saliency analysis.
- Removed the inference that UB–IIUM differences represent ethnicity effects.
- Corrected the description of Ciconelle et al. and qualified the age range of Franco et al.
- Removed Lukacs and Kuswandari as direct evidence for adult OPG; it remains optional indirect context only.

## Methodological Changes

- Added internal UB, internal IIUM, UB→IIUM, and IIUM→UB as the core matrix, subject to data feasibility.
- Made patient-level grouping, duplicate audit, and no test-set tuning explicit prerequisites.
- Added observed transfer/generalization gap rather than causal “population effect.”
- Added metadata-aware error analysis and a primary-metric/uncertainty decision.
- Reframed ResNet-50 as an established benchmark, not an opponent that must lose.

## Remaining Questions

- Whether patient identifiers and repeated OPGs exist.
- Whether acquisition device/protocol and age/sex metadata are available and comparable.
- Whether both cohort sizes support all four matrix cells and confidence intervals.
- Whether the supervisor approves the cross-cohort title and ResNet-50 benchmark.

## [PERLU DIKONFIRMASI]

- Exact dataset file and cohort counts.
- Patient-level identifier availability and duplicate status.
- Individual ethnicity/population metadata; do not infer it from institution/country.
- Device, manufacturer, acquisition, resolution, and preprocessing metadata.
- Ethics/permission status.
- Final model-selection protocol and primary metric.

## Reviewer Verdict

The proposal can be made defensible, but the revised scientific focus must be cross-cohort transfer/generalization under explicit limitations. No result may be interpreted as an ethnic or biological causal effect unless the dataset contains appropriate individual-level information and the design supports that inference.

# Iteration 2

## Scientific Problems Found

- [MODERATE] The revised RQ3 could still be read as a causal explanatory question; it was narrowed to descriptive association/context analysis.
- [MODERATE] “External validation” could be conflated with the planned cross-dataset test. The wording was changed to “external test/cross-dataset evaluation,” while the stronger validation claim remains reserved for the limitations.
- [MODERATE] One benefit statement still used “lintas populasi” despite the more defensible cross-cohort framing.
- [MINOR] The draft contained a duplicated diagram placeholder.

Adversarial review verdicts:

- Reviewer A (forensic odontology): the proposal is appropriately probabilistic and no longer treats the output as definitive identification; adult status, label definition, and biological metadata remain confirmation items.
- Reviewer B (machine learning): the internal/cross-dataset matrix, patient-level split prerequisite, no-external-test-tuning rule, and ResNet-50 benchmark are methodologically aligned. The split remains conditional on patient identifiers and duplicate auditing.
- Reviewer C (experimental methodology): the central comparison is answerable by the proposed matrix. Metadata and Grad-CAM are exploratory analyses and must not be presented as causal explanations.
- Reviewer D (examiner): the defensible answer to “where is the research?” is cross-cohort transfer analysis under site/population confounding, not EfficientNet-B4 superiority.

## Literature Investigated

- A second targeted search cycle checked whether EfficientNet-family use, adult OPG sex classification, and cross-cohort/external validation undermine the proposed framing. Hougaz et al. (2023) and Park et al. (2024) support rejecting architecture-only novelty.
- A second generalization-focused search cycle checked external-validation terminology and acquisition/site shift. Yu et al. (2022) supports treating internal performance as insufficient evidence of transportability, but does not justify a dental-specific “first study” claim.
- A second interpretability-focused search cycle checked Grad-CAM usage and limitations. The proposal retains only the foundational method citation (Selvaraju et al., 2017) and limits interpretation to qualitative saliency/failure-case inspection.

## Changes Made

- Narrowed RQ3 and its objective to exploratory, descriptive association/context analysis.
- Replaced the remaining “lintas populasi” benefit wording with “lintas cohort/dataset.”
- Replaced the potentially ambiguous “evaluasi eksternal” wording in the validation definition with “pengujian eksternal/lintas dataset.”
- Removed the duplicate diagram placeholder.

## Claims Removed or Softened

- No claim that site-level performance differences reveal ethnicity, population biology, or causality.
- No claim that an external test is equivalent to clinical or deployment validation.
- No claim that Grad-CAM identifies the anatomically causal or most important region.

## Methodological Changes

- The RQ–objective–experiment trace is now: internal UB/IIUM and bidirectional UB↔IIUM cross-dataset tests → balanced accuracy/AUROC plus supporting metrics and patient-level bootstrap where feasible → descriptive transfer gap and exploratory error/metadata analysis.
- Unknown dataset facts remain explicit `[PERLU DIKONFIRMASI]` items rather than being filled with assumptions.

## Remaining Questions

- The research design is defensible at proposal level, but feasibility of the full matrix depends on cohort sizes, patient identifiers, and data permissions.
- The final title should be confirmed by the supervisor; the working title keeps EfficientNet-B4 visible while placing cross-cohort evaluation first.

## [PERLU DIKONFIRMASI]

- Patient identifier/repeated-image availability and deduplication method.
- Exact unique-patient and image counts, adult threshold, label definition, and class balance.
- Device/site/acquisition metadata and whether the two cohorts use comparable preprocessing.
- Ethics and data-use permissions.
- Final split proportions, seeds/repeated runs, pretrained-weight source, training hyperparameters, and primary-metric decision after dataset audit.
- Supervisor approval of the working title and the ResNet-50 baseline.

## Reviewer Verdict

No new critical or major scientific flaw was identified in the revised framing. The proposal now investigates cross-cohort transportability of OPG sex-classification models, with EfficientNet-B4 as the prespecified main architecture and ResNet-50 as a benchmark. Remaining risks are conditional data-governance and reproducibility decisions, not issues that should be silently guessed.

# Iteration 3

## Scientific Problems Found

- [MINOR] The reference heading still said “sementara” although the current working reference list had been checked for the citations used in the revised chapters.

## Literature Investigated

- No new search was required. The cited evidence was rechecked against the verified DOI and publisher/index records documented in Iteration 1 and Iteration 2.

## Changes Made

- Changed the heading to `DAFTAR REFERENSI` and synchronized the DOCX.

## Claims Removed or Softened

- None. The scientific claim boundaries remain unchanged.

## Methodological Changes

- None. The RQ–experiment–metric trace remains consistent.

## Remaining Questions

- Only dataset- and protocol-specific confirmations listed below remain.

## [PERLU DIKONFIRMASI]

- The unresolved data, ethics, and training-protocol decisions listed under Iteration 2 remain open.

## Reviewer Verdict

No critical, major, or moderate issue found in this pass.

# Iteration 4

## Scientific Problems Found

- No critical, major, or moderate problem identified. A final read-through found only the already documented minor presentation issue, which was corrected in Iteration 3.

## Literature Investigated

- No additional literature search was necessary; all central claims are tied to the verified references listed in the proposal and final review.

## Changes Made

- None. Rewriting further would not resolve the remaining unknown dataset facts.

## Claims Removed or Softened

- None.

## Methodological Changes

- None.

## Remaining Questions

- The proposal is ready for supervisor review, subject to completion of the explicit `[PERLU DIKONFIRMASI]` items before execution.

## [PERLU DIKONFIRMASI]

- See the consolidated list in `FINAL_REVIEW.md`.

## Reviewer Verdict

Two final review passes found no substantive scientific defect. The stopping criteria are met for the drafting stage: no unresolved critical/major finding or RQ–experiment mismatch remains in the information currently available.
