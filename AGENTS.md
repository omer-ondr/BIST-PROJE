# Repository Guidelines

## Project Structure & Module Organization

This workspace currently contains the project specification, `Engineering Economics Project_2026_CSE-481.pdf`, and an empty placeholder, `Yeni Metin Belgesi.txt`. No source, test, or asset directories exist yet. Read the PDF before implementing requirements for the BIST 100 educational financial analytics system.

When implementation begins, organize Python modules under `src/`, automated checks under `tests/`, and architecture notes and research documentation under `docs/`. Keep data ingestion, deterministic calculations, backtesting, and agent orchestration in separate modules. These directories are proposed conventions, not existing infrastructure.

## Build, Test, and Development Commands

No dependency manifest, application entry point, build pipeline, or test runner is configured. Do not assume commands such as `npm test` or `make build` work.

Useful PowerShell inspection commands:

- `Get-ChildItem -Force`: inspect the workspace, including hidden files.
- `Get-Content -LiteralPath ./AGENTS.md`: read contributor instructions.

When adding executable code, document exact installation, local execution, and test commands in a README and declare dependencies in a versioned manifest.

## Coding Style & Naming Conventions

For new Python code, use four-space indentation, `snake_case` for modules and functions, and `PascalCase` for classes. Choose explicit names for units, return horizons, and publication timestamps. Keep calculations deterministic and separate from LLM explanations. No formatter or linter is currently configured; document any tooling introduced.

## Testing Guidelines

No testing framework or coverage threshold exists. For future Python tests, prefer pytest with `tests/test_<module>.py` naming. Cover indicator calculations, missing data, disclosure-date alignment, and prevention of look-ahead bias. Use fixed fixtures rather than live financial feeds for reproducible checks. Document backtest assumptions, transaction costs, and out-of-sample validation.

## Commit & Pull Request Guidelines

This directory is not currently a Git repository, so no historical commit convention can be inferred. When version control is initialized, use concise imperative messages, such as `Add disclosure timestamp validation`. Pull requests should describe the change, reference relevant assignment requirements or issues, and report validation performed and limitations.

## Research & Configuration Boundaries

Preserve the original specification. Keep credentials out of committed files. Record data provenance and publication timestamps, and respect source licensing. The assignment prohibits broker connections, real orders, real-money management, and personalized investment advice.
