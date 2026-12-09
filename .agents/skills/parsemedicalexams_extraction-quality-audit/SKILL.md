---
name: parsemedicalexams_extraction-quality-audit
description: Audit document extraction quality against original sources. Use to investigate suspected defects, benchmark document groups, review output before deployment, or validate pipeline, prompt, and model changes. Scan for failures, sample by risk, verify with vision, and report observed quality and coverage.
---

# Extraction Quality Audit

Confirm the selected profile, source directory, extraction output directory,
and review scope. Use existing outputs with structured metadata and compare
them with the original documents using vision. Record any missing sources or
pages as unverified.

Keep run configuration, inventories, samples, verification records, and
reports in a private directory outside the checkout and source document
directories. If the user chooses a work folder inside the checkout, verify
effective Git exclusion before writing private metadata. Keep the original
documents and extraction outputs read-only.

## Scan and select

From the repository root, use the project's Python environment with PyYAML.
Set these variables to the verified paths and selected profile:

```sh
audit_scripts=.agents/skills/parsemedicalexams_extraction-quality-audit/scripts
audit_artifacts=/absolute/private-audit
audit_sources=/absolute/selected-sources
audit_outputs=/absolute/selected-outputs
audit_profile=selected_profile

python3 "$audit_scripts/sentinel_scan.py" \
  --output-dir "$audit_outputs" --json-output "$audit_artifacts/sentinel_failures.json"

python3 "$audit_scripts/generate_inventory.py" \
  --input-dir "$audit_sources" --output-dir "$audit_outputs" \
  --profile-name "$audit_profile" --output "$audit_artifacts/inventory.json"

python3 "$audit_scripts/stratified_sampling.py" \
  --inventory "$audit_artifacts/inventory.json" \
  --sentinel-report "$audit_artifacts/sentinel_failures.json" \
  --target-size 30 --output "$audit_artifacts/sample.json"
```

Report sentinel counts first. Record literal pipeline failure text in pages or
summaries as confirmed extraction failures. Triage narration in place of
transcription and matched placeholders before scoring ordinary output. Include
every matched sentinel document once, even when the sample exceeds its target.
Reconcile missing or ambiguous matches against the full document directory and
inventory before continuing.

Use `(profile, doc_stem)` for selection and verification. Keep all known
`LOW_CONF` and `COMPLEX` cases in scope and include available error-flagged
cases. Check actual coverage across profile, category, era, page count, and
confidence, including a high-confidence baseline where budget permits. Unknown
confidence stays unknown. A target of 25–30 is a review budget, and mandatory
cases take precedence. Use the [sampling methodology](references/sampling_methodology.md)
for larger corpora, tag definitions, priorities, and per-audit configuration.
Pass `--config` only for an existing private config and use `--seed` for
reproducibility, including seed 0. Changes to tag definitions belong in scoped
implementation work with tests.

## Verify against the source

Create `path_config.json` in the private artifact directory with
`{"input_dir": "/absolute/selected-sources"}` for the selected source directory.
The helper uses it to find a flat `<doc_stem>.pdf` under that directory. Surface
a layout mismatch before changing helper code.

```sh
python3 "$audit_scripts/verification_framework.py" \
  --sample "$audit_artifacts/sample.json" \
  --results "$audit_artifacts/verification_results.json" \
  --path-config "$audit_artifacts/path_config.json"
```

The helper shows the next document and can report progress with
`--show-progress`.

For each selected document, review the source, all page outputs, and any
summary. Record hard failures before rating other content. Use the
[verification checklist](references/verification_checklist.md) for evidence,
scoring rubrics, and record structure:

- **Metadata:** Compare dates, title, category, facility, clinician, and structured fields.
- **Transcription:** Score completeness, accuracy, and layout. Check measurements, units, negations, and meaningful wording against the source.
- **Terminology:** Rate Excellent, Good, Fair, or Poor. For medical reports, use the [medical terminology guide](references/medical_terminology_guide.md) for clinical terms, diacritics, findings, and units. Apply equivalent domain checks to other documents.
- **Summary:** Check key findings, detail, accuracy, omissions, and unsupported statements.
- **Multi-page documents:** Check page order, metadata consistency, duplication, and cross-page references.
- **Confidence:** Investigate why confidence is low and score actual quality independently. Check for defects in high-confidence outputs too.

Save findings incrementally in the results file using the helper's
`create_verification_template()` structure. Keep the explicit profile and
document stem on every record. Use `null` for unrated dimensions and reserve
zero for an observed score. Preserve historical unbound records. Reconcile
duplicates and disclose the number of unbound or out-of-sample records excluded
from the report.

## Report findings

```sh
python3 "$audit_scripts/report_generator.py" \
  --inventory "$audit_artifacts/inventory.json" --sample "$audit_artifacts/sample.json" \
  --results "$audit_artifacts/verification_results.json" \
  --sentinel-report "$audit_artifacts/sentinel_failures.json" \
  --output "$audit_artifacts/QUALITY_REPORT.md"
```

Use the same sentinel JSON for sampling and reporting. Keep destinations
separate from inputs, including aliases via links. The helpers protect their
explicit inputs from output collisions. Preserve separate concurrency checks.

Use the [report guide](references/report_template.md) to review corpus size,
selection, recorded review, missing evidence, and critical-case denominators.
Selection and a saved record are distinct from verified correctness. Explain
the most consequential defects with source-versus-output evidence. Compare
groups, confidence reliability, and error patterns only where the reviewed
records support comparison. State each denominator and distinguish repeated
patterns from isolated errors. Critical examples include missing findings,
fabricated content, and wrong identity. Wrong measurements, dates, or domain
terms can be major errors. Formatting variation without loss of meaning can
be minor.

Observed score averages and A–F ratings describe the reviewed subset. Missing
ratings remain N/A. A priority sample does not establish population accuracy,
a margin of error, or production readiness. Apply an acceptance decision only
when both caller-approved criteria and supporting evidence are available.
Tie any proposed tuning or reprocessing to specific findings.

For helper changes or workflow validation, run the existing synthetic fixtures
from the repository root:

```sh
python3 -m unittest discover -s .agents/skills/parsemedicalexams_extraction-quality-audit/tests -v
```
