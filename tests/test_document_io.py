import os
import shutil
from types import SimpleNamespace

import pytest
import pyvips

from parsemedicalexams.document_io import (
    collect_output_assertions,
    copy_source_pdf,
    extract_doc_date_prefix,
    frontmatter_to_exam,
    get_document_output_issue,
    parse_frontmatter,
    pdf_copy_is_current,
    purge_orphan_output_dirs,
    save_transcription_file,
    validate_frontmatter,
    validate_local_pdf,
    validate_orphan_output_dirs,
    write_markdown_with_frontmatter,
)
from parsemedicalexams.models import ExamRecord
from parsemedicalexams.regeneration import regenerate_summaries


def make_exam(**overrides):
    exam = ExamRecord(
        exam_date="2024-01-15",
        exam_name_raw="RX TORAX PA Y LAT",
        exam_name_standardized="Chest X-Ray PA and Lateral",
        exam_type="imaging",
        physician_name="Dr. Smith",
        facility_name="Hospital Central",
        department="Radiology",
        page_number=1,
        source_file="exam.pdf",
        prompt_variant="transcription_system",
        page_kind="chart",
        validation_status="ok",
        failure_type=None,
        source_mode="hybrid",
        chart_type="audiogram",
        chart_data_status="ok",
        transcription_confidence=0.95,
        retry_attempts=2,
        transcription="Structured exam transcription body.",
    )
    for key, value in overrides.items():
        setattr(exam, key, value)
    return exam


def test_frontmatter_round_trip_preserves_extended_fields(tmp_path):
    doc_dir = tmp_path / "exam"
    doc_dir.mkdir()
    exam = make_exam()

    save_transcription_file([exam], doc_dir, "exam", 1)

    content = (doc_dir / "exam.001.md").read_text(encoding="utf-8")
    frontmatter, transcription = parse_frontmatter(content)
    rebuilt = frontmatter_to_exam(frontmatter, transcription, 1, "exam.pdf")

    assert rebuilt.transcription == exam.transcription
    assert rebuilt.page_kind == "chart"
    assert rebuilt.validation_status == "ok"
    assert rebuilt.source_mode == "hybrid"
    assert rebuilt.chart_type == "audiogram"
    assert rebuilt.chart_data_status == "ok"
    assert rebuilt.transcription_confidence == 0.95


def test_parse_frontmatter_does_not_trust_invalid_field_types():
    content = """---
exam_date: '2024-01-15'
exam_name_raw: 123
title: Valid Title
category: invalid-category
page: "1"
source: exam.pdf
prompt_variant: 42
page_kind: bad-kind
validation_status: ok
source_mode: bad-mode
chart_type: audiogram
chart_data_status: wrong-status
retry_attempts: true
confidence: false
---

Body text.
"""

    frontmatter, _ = parse_frontmatter(content)

    assert "exam_date" in frontmatter
    assert "title" in frontmatter
    assert "exam_name_raw" not in frontmatter
    assert "category" not in frontmatter
    assert "page" not in frontmatter
    assert "prompt_variant" not in frontmatter
    assert "page_kind" not in frontmatter
    assert frontmatter["validation_status"] == "ok"
    assert "source_mode" not in frontmatter
    assert frontmatter["chart_type"] == "audiogram"
    assert "chart_data_status" not in frontmatter
    assert "retry_attempts" not in frontmatter
    assert "confidence" not in frontmatter


def test_get_document_output_issue_detects_changed_source_pdf(tmp_path):
    source_pdf = tmp_path / "exam.pdf"
    source_pdf.write_bytes(b"new-source")

    output_path = tmp_path / "out"
    doc_dir = output_path / "exam"
    doc_dir.mkdir(parents=True)
    (doc_dir / "exam.pdf").write_bytes(b"old-source")

    assert (
        get_document_output_issue(source_pdf, output_path)
        == "source PDF changed since last processing"
    )


def test_get_document_output_issue_ignores_metadata_only_pdf_changes(tmp_path):
    source_pdf = tmp_path / "exam.pdf"
    source_pdf.write_bytes(b"same-source")

    output_path = tmp_path / "out"
    doc_dir = output_path / "exam"
    doc_dir.mkdir(parents=True)
    copied_pdf = doc_dir / "exam.pdf"
    shutil.copy2(source_pdf, copied_pdf)

    new_mtime = source_pdf.stat().st_mtime + 5
    os.utime(source_pdf, (new_mtime, new_mtime))

    (doc_dir / ".skip").write_text(
        "status: skipped\nsource: exam.pdf\nreason: not a medical exam\n",
        encoding="utf-8",
    )

    assert get_document_output_issue(source_pdf, output_path) is None


def test_pdf_copy_is_current_accepts_sub_microsecond_mtime_drift(tmp_path, monkeypatch):
    source_pdf = tmp_path / "exam.pdf"
    copied_pdf = tmp_path / "copied.pdf"
    source_pdf.write_bytes(b"same-source")
    copied_pdf.write_bytes(b"same-source")

    source_stat = source_pdf.stat()
    os.utime(copied_pdf, ns=(source_stat.st_atime_ns, source_stat.st_mtime_ns + 100))

    monkeypatch.setattr(
        "parsemedicalexams.document_io._files_have_same_content",
        lambda *_: (_ for _ in ()).throw(AssertionError("hash fallback should not run")),
    )

    assert pdf_copy_is_current(source_pdf, copied_pdf) is True


def test_copy_source_pdf_propagates_permission_error(tmp_path, monkeypatch):
    source_pdf = tmp_path / "exam.pdf"
    source_pdf.write_bytes(b"source")
    doc_dir = tmp_path / "out"
    doc_dir.mkdir()

    def deny_copy(*args, **kwargs):
        raise PermissionError("denied")

    monkeypatch.setattr("parsemedicalexams.document_io.shutil.copy2", deny_copy)

    with pytest.raises(PermissionError, match="denied"):
        copy_source_pdf(source_pdf, doc_dir)


def test_copy_source_pdf_refreshes_read_only_existing_copy(tmp_path):
    source_pdf = tmp_path / "exam.pdf"
    source_pdf.write_bytes(b"new-source")
    doc_dir = tmp_path / "out"
    doc_dir.mkdir()
    copied_pdf = doc_dir / source_pdf.name
    copied_pdf.write_bytes(b"old-source")
    copied_pdf.chmod(0o400)

    copy_source_pdf(source_pdf, doc_dir)

    assert copied_pdf.read_bytes() == b"new-source"


def test_validate_local_pdf_rejects_cloud_placeholder(tmp_path, monkeypatch):
    source_pdf = tmp_path / "exam.pdf"
    source_pdf.write_bytes(b"%PDF-1.7\n")
    monkeypatch.setattr(
        "parsemedicalexams.document_io._is_cloud_placeholder",
        lambda _: True,
    )

    with pytest.raises(OSError, match="Make the file available offline"):
        validate_local_pdf(source_pdf)


def test_validate_local_pdf_rejects_non_pdf_content(tmp_path):
    source_pdf = tmp_path / "exam.pdf"
    source_pdf.write_bytes(b"not actually a PDF")

    with pytest.raises(ValueError, match="does not contain a PDF header"):
        validate_local_pdf(source_pdf)


def test_get_document_output_issue_rejects_transcription_without_prompt_variant(
    tmp_path, monkeypatch
):
    source_pdf = tmp_path / "exam.pdf"
    source_pdf.write_bytes(b"source")
    monkeypatch.setattr("parsemedicalexams.document_io.count_pdf_pages", lambda _: 1)

    output_path = tmp_path / "out"
    doc_dir = output_path / source_pdf.stem
    doc_dir.mkdir(parents=True)
    shutil.copy2(source_pdf, doc_dir / source_pdf.name)
    pyvips.Image.black(20, 20, bands=3).jpegsave(str(doc_dir / "exam.001.jpg"))
    write_markdown_with_frontmatter(
        doc_dir / "exam.001.md",
        {
            "exam_date": "2024-01-15",
            "exam_name_raw": "Legacy exam",
            "title": "Legacy exam",
            "category": "other",
            "page": 1,
            "source": "exam.pdf",
        },
        "Legacy transcription body long enough to pass content checks.\n",
    )
    (doc_dir / "exam.summary.md").write_text(
        (
            "---\n"
            "exam_date: '2024-01-15'\n"
            "exam_name_raw: Summary\n"
            "title: Summary\n"
            "category: other\n"
            "---\n\n"
            "Legacy summary body long enough to satisfy summary validation.\n"
        ),
        encoding="utf-8",
    )

    assert (
        get_document_output_issue(source_pdf, output_path)
        == "invalid transcription output in exam.001.md: missing_prompt_variant"
    )


def test_extract_doc_date_prefix_reads_prefix():
    assert extract_doc_date_prefix("2025-08-22 - exame - questionario noite") == "2025-08-22"
    assert extract_doc_date_prefix("questionario noite") is None


def test_get_document_output_issue_accepts_semantic_date_different_from_prefix(
    tmp_path, monkeypatch
):
    source_pdf = tmp_path / "2025-08-22 - exam.pdf"
    source_pdf.write_bytes(b"source")
    monkeypatch.setattr("parsemedicalexams.document_io.count_pdf_pages", lambda _: 1)

    output_path = tmp_path / "out"
    doc_dir = output_path / source_pdf.stem
    doc_dir.mkdir(parents=True)
    shutil.copy2(source_pdf, doc_dir / source_pdf.name)
    pyvips.Image.black(20, 20, bands=3).jpegsave(str(doc_dir / f"{source_pdf.stem}.001.jpg"))

    exam = make_exam(
        exam_date="1984-11-16",
        page_kind="text",
        chart_type=None,
        chart_data_status=None,
        source_file=source_pdf.name,
    )
    save_transcription_file([exam], doc_dir, source_pdf.stem, 1)
    (doc_dir / f"{source_pdf.stem}.summary.md").write_text(
        (
            "---\n"
            "exam_date: '2025-08-22'\n"
            "exam_name_raw: Summary\n"
            "category: other\n"
            "title: Summary\n"
            "---\n\n"
            "Long enough summary body with clinically meaningful details "
            "to satisfy the summary output validator.\n"
        ),
        encoding="utf-8",
    )

    assert get_document_output_issue(source_pdf, output_path) is None


def test_get_document_output_issue_accepts_skip_marker(tmp_path):
    source_pdf = tmp_path / "exam.pdf"
    source_pdf.write_bytes(b"source")

    output_path = tmp_path / "out"
    doc_dir = output_path / source_pdf.stem
    doc_dir.mkdir(parents=True)
    shutil.copy2(source_pdf, doc_dir / source_pdf.name)
    (doc_dir / ".skip").write_text(
        "status: skipped\nsource: exam.pdf\nreason: not a medical exam\n",
        encoding="utf-8",
    )

    assert get_document_output_issue(source_pdf, output_path) is None


def test_get_document_output_issue_detects_page_image_count_mismatch(tmp_path, monkeypatch):
    source_pdf = tmp_path / "exam.pdf"
    source_pdf.write_bytes(b"source")
    monkeypatch.setattr("parsemedicalexams.document_io.count_pdf_pages", lambda _: 2)

    output_path = tmp_path / "out"
    doc_dir = output_path / source_pdf.stem
    doc_dir.mkdir(parents=True)
    shutil.copy2(source_pdf, doc_dir / source_pdf.name)
    (doc_dir / "exam.001.jpg").write_bytes(b"jpg")

    exam = make_exam(
        page_kind="text",
        chart_type=None,
        chart_data_status=None,
        source_file=source_pdf.name,
    )
    save_transcription_file([exam], doc_dir, source_pdf.stem, 1)
    (doc_dir / "exam.summary.md").write_text(
        (
            "---\n"
            "exam_date: '2024-01-15'\n"
            "exam_name_raw: Summary\n"
            "title: Summary\n"
            "category: other\n"
            "---\n\n"
            "Long enough summary body.\n"
        ),
        encoding="utf-8",
    )

    assert (
        get_document_output_issue(source_pdf, output_path)
        == "page image count mismatch (1 images, 2 PDF pages)"
    )


def test_validate_orphan_output_dirs_detects_output_without_source_pdf(tmp_path):
    input_path = tmp_path / "input"
    output_path = tmp_path / "out"
    input_path.mkdir()
    output_path.mkdir()

    (input_path / "exam.pdf").write_bytes(b"pdf")
    (output_path / "exam").mkdir()
    (output_path / "orphan").mkdir()
    (output_path / "logs").mkdir()

    issues = validate_orphan_output_dirs(output_path, input_path)

    assert issues == ["orphan: output directory has no matching source PDF"]


def test_purge_orphan_output_dirs_deletes_output_without_source_pdf(tmp_path):
    input_path = tmp_path / "input"
    output_path = tmp_path / "out"
    input_path.mkdir()
    output_path.mkdir()

    (input_path / "exam.pdf").write_bytes(b"pdf")
    (output_path / "exam").mkdir()
    orphan_dir = output_path / "orphan"
    orphan_dir.mkdir()
    (output_path / "logs").mkdir()

    deleted = purge_orphan_output_dirs(output_path, input_path)

    assert deleted == ["orphan"]
    assert not orphan_dir.exists()
    assert (output_path / "exam").exists()
    assert (output_path / "logs").exists()


def test_collect_output_assertions_groups_all_post_run_issues(tmp_path):
    input_path = tmp_path / "input"
    output_path = tmp_path / "out"
    input_path.mkdir()
    output_path.mkdir()

    source_pdf = input_path / "exam.pdf"
    source_pdf.write_bytes(b"pdf")
    orphan_dir = output_path / "orphan"
    orphan_dir.mkdir()

    grouped = collect_output_assertions([source_pdf], output_path, input_path)

    assert grouped["output bundle issues"] == ["exam: missing output folder"]
    assert grouped["orphaned output directories"] == [
        "orphan: output directory has no matching source PDF"
    ]
    assert orphan_dir.exists()


def test_collect_output_assertions_reports_orphans_without_deleting_them(tmp_path):
    input_path = tmp_path / "input"
    output_path = tmp_path / "out"
    input_path.mkdir()
    output_path.mkdir()

    source_pdf = input_path / "2025-08-22 - exam.pdf"
    source_pdf.write_bytes(b"pdf")
    orphan_stem = "2025-08-23 - old exam"
    orphan_dir = output_path / orphan_stem
    orphan_dir.mkdir()
    write_markdown_with_frontmatter(
        orphan_dir / f"{orphan_stem}.001.md",
        {
            "exam_date": "1984-11-16",
            "exam_name_raw": "Old Exam",
            "title": "Old Exam",
            "category": "other",
            "page": 1,
            "source": f"{orphan_stem}.pdf",
        },
        "Body text long enough to avoid output-level empty checks.\n",
    )

    grouped = collect_output_assertions([source_pdf], output_path, input_path)

    assert "frontmatter issues" not in grouped
    assert grouped["orphaned output directories"] == [
        f"{orphan_stem}: output directory has no matching source PDF"
    ]
    assert orphan_dir.exists()


def test_validate_frontmatter_accepts_semantic_date_different_from_prefix(tmp_path):
    output_path = tmp_path / "out"
    doc_stem = "2025-08-22 - exam"
    doc_dir = output_path / doc_stem
    doc_dir.mkdir(parents=True)

    exam = make_exam(
        exam_date="1984-11-16",
        page_kind="text",
        chart_type=None,
        chart_data_status=None,
        source_file=f"{doc_stem}.pdf",
    )
    save_transcription_file([exam], doc_dir, doc_stem, 1)

    issues = validate_frontmatter(output_path)

    assert issues == []


def test_validate_frontmatter_detects_page_metadata_invariants(tmp_path):
    output_path = tmp_path / "out"
    doc_stem = "2025-08-22 - exam"
    doc_dir = output_path / doc_stem
    doc_dir.mkdir(parents=True)

    write_markdown_with_frontmatter(
        doc_dir / f"{doc_stem}.001.md",
        {
            "exam_date": "2025-08-22",
            "exam_name_raw": "Raw name",
            "title": "Title",
            "category": "not-a-category",
            "page": 2,
            "source": "wrong.pdf",
        },
        "Body text long enough to avoid output-level empty checks.\n",
    )

    issues = validate_frontmatter(output_path)

    assert f"missing_fields=['category']: {doc_stem}.001.md" in issues
    assert f"page_number_mismatch_filename: {doc_stem}.001.md" in issues
    assert f"source_mismatch_doc_pdf: {doc_stem}.001.md" in issues
    assert f"missing_prompt_variant: {doc_stem}.001.md" in issues


def test_validate_frontmatter_detects_invalid_enhanced_page_metadata(tmp_path):
    output_path = tmp_path / "out"
    doc_stem = "2025-08-22 - exam"
    doc_dir = output_path / doc_stem
    doc_dir.mkdir(parents=True)

    write_markdown_with_frontmatter(
        doc_dir / f"{doc_stem}.001.md",
        {
            "exam_date": "2025-08-22",
            "exam_name_raw": "Raw name",
            "title": "Title",
            "category": "other",
            "page": 1,
            "source": f"{doc_stem}.pdf",
            "prompt_variant": "chart_transcription_system",
            "page_kind": "text",
            "validation_status": "ok",
            "source_mode": "hybrid",
            "chart_type": "audiogram",
            "chart_data_status": "non_discrete_visual",
            "failure_type": "hard_failure",
        },
        "Body text long enough to avoid output-level empty checks.\n",
    )

    issues = validate_frontmatter(output_path)

    assert f"chart_type_without_chart_page: {doc_stem}.001.md" in issues
    assert f"discrete_chart_missing_ok_status: {doc_stem}.001.md" in issues
    assert f"ok_page_has_failure_type: {doc_stem}.001.md" in issues
    assert f"failure_type_without_failed_status: {doc_stem}.001.md" in issues


def test_validate_frontmatter_rejects_page_only_fields_on_summary(tmp_path):
    output_path = tmp_path / "out"
    doc_stem = "2025-08-22 - exam"
    doc_dir = output_path / doc_stem
    doc_dir.mkdir(parents=True)

    write_markdown_with_frontmatter(
        doc_dir / f"{doc_stem}.summary.md",
        {
            "exam_date": "2025-08-22",
            "exam_name_raw": "Raw name",
            "title": "Title",
            "category": "other",
            "page": 1,
            "source": f"{doc_stem}.pdf",
        },
        "Long enough summary body content for the metadata validator.\n",
    )

    issues = validate_frontmatter(output_path)

    assert f"summary_has_page_fields=['page', 'source']: {doc_stem}.summary.md" in issues


def test_regenerate_summaries_reads_markdown_and_writes_summary(tmp_path, monkeypatch):
    output_path = tmp_path / "out"
    doc_dir = output_path / "exam"
    doc_dir.mkdir(parents=True)
    save_transcription_file(
        [make_exam(page_kind="text", chart_type=None, chart_data_status=None)], doc_dir, "exam", 1
    )

    monkeypatch.setattr(
        "parsemedicalexams.regeneration.summarize_document",
        lambda exams, model_id, client, max_input_tokens: (
            "Comprehensive summary with enough length to pass validation."
        ),
    )

    config = SimpleNamespace(
        summarize_model_id="fake-model",
        summarize_max_input_tokens=1000,
    )

    total = regenerate_summaries(output_path, config, client=object())

    assert total == 1
    summary_path = doc_dir / "exam.summary.md"
    assert summary_path.exists()
    assert "Comprehensive summary" in summary_path.read_text(encoding="utf-8")
