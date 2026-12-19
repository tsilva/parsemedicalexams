<p align="center">
  <img src="https://raw.githubusercontent.com/tsilva/parsemedicalexams/main/logo.png" alt="parsemedicalexams" width="420" />
  <br />
  <!-- repo-tagline:start -->
  <strong>🏥 Extract and summarize medical exam PDFs with vision AI 📄</strong>
  <!-- repo-tagline:end -->
</p>

<p align="center">
  <a href="https://github.com/tsilva/parsemedicalexams/actions/workflows/ci.yml?query=branch%3Amain"><img src="https://img.shields.io/github/actions/workflow/status/tsilva/parsemedicalexams/ci.yml?branch=main&amp;label=CI" alt="CI workflow status on main" /></a>
  <a href="https://pypi.org/project/parsemedicalexams/"><img src="https://img.shields.io/pypi/v/parsemedicalexams?label=PyPI" alt="Latest parsemedicalexams version on PyPI" /></a>
  <a href="https://github.com/tsilva/parsemedicalexams/blob/main/pyproject.toml"><img src="https://img.shields.io/badge/Python-%E2%89%A53.11-blue" alt="Python 3.11 or newer" /></a>
  <a href="https://github.com/tsilva/parsemedicalexams/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue" alt="MIT license" /></a>
</p>

parsemedicalexams converts medical exam PDFs into structured Markdown for a
personal record. It renders pages with Poppler and uses a configured image-capable
model gateway for extraction and review.

## Get started

Install Poppler and uv, then run from the checkout:

```bash
uv tool install . --editable
```

Follow the [profile setup](https://github.com/tsilva/parsemedicalexams/blob/main/docs/parsemedicalexams-guide.md#configure) to point
the parser at private input and output folders. Review the generated Markdown
against the original report before filing it. Only send documents you can
share with the configured service.

[Medical exam parser setup and output guide](https://github.com/tsilva/parsemedicalexams/blob/main/docs/parsemedicalexams-guide.md).

## License

[MIT License](https://github.com/tsilva/parsemedicalexams/blob/main/LICENSE).
