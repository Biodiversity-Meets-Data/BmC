# Code & Contribution Guidelines

This document outlines the coding, documentation, issue tracking, and Git workflow standards for this repository. Following these guidelines ensures our codebase stays readable, maintainable, and compatible with our automated versioning pipeline.

## 1. Function Documentation (NumPy Docstring Style)

All public functions, classes, and methods must be documented using the **NumPy docstring format**. Every docstring should include a concise one-line summary, followed by `Parameters`, `Returns`, and (when applicable) `Raises` and `Examples`.

### Structure

* **Short summary:** One-line description in the imperative mood (e.g., "Process...", "Calculate...", "Return...").
* **Parameters:** List each parameter with its name, type, and description. Include default values for optional parameters.
* **Returns:** Specify the return type(s) and what the returned object represents.
* **Raises:** Document any exceptions that callers should expect to handle.

### Example

```python
def process_geometries(geometries, crs="EPSG:4326", allow_mixed=True):
    """Process and normalize a collection of vector geometries.

    Filters invalid geometries and optionally standardizes mixed geometry
    types into a unified structure for downstream cube operations.

    Parameters
    ----------
    geometries : list of shapely.geometry.base.BaseGeometry
        Input vector geometries to be processed.
    crs : str, optional
        Coordinate reference system identifier, by default "EPSG:4326".
    allow_mixed : bool, optional
        If True, permits mixed geometry types (e.g., Points and Polygons)
        within the same collection, by default True.

    Returns
    -------
    dict
        A dictionary containing the validated geometries under ``"data"``
        and the target CRS under ``"crs"``.

    Raises
    ------
    ValueError
        If ``geometries`` is empty or contains unsupported types when
        ``allow_mixed`` is False.

    Examples
    --------
    >>> result = process_geometries(raw_shapes, crs="EPSG:3857")
    >>> result["crs"]
    'EPSG:3857'
    """
    if not geometries:
        raise ValueError("Input geometry list cannot be empty.")

    # ... implementation ...
```

## 2. Inline Comments

Inline comments should clarify **why** a piece of code exists or explain non-obvious logic—not restate **what** the code is already doing.

### Best Practices

* **Explain intent, not mechanics:** Focus on business logic, edge cases, workarounds, or mathematical/domain assumptions.
* **Keep them concise and current:** Update or remove comments whenever you refactor the surrounding code.
* **Formatting:** Start with `# ` (hash followed by a single space). Place block comments on the line *above* the code they describe. Use end-of-line comments sparingly and separate them by at least two spaces from the statement.
* **Actionable tags:** Use `# TODO:` for planned improvements and `# FIXME:` for known issues, ideally referencing a GitHub issue number (e.g., `# TODO(#42): Add streaming support for large OSM extracts`).

### Good vs. Bad Examples

```python
# Bad: Restates the code
x = x + 1  # Increment x by 1

# Good: Explains the reason behind the logic
# Offset by 1 because the external API uses 1-based indexing for tile grids
x = x + 1

# Bad: Vague comment
# Fix bug here
geom = geom.buffer(0)

# Good: Explains the specific edge case
# Apply a zero-width buffer to repair self-intersecting polygons from raw OSM data
geom = geom.buffer(0)
```

## 3. Raising Issues & Issue Templates

Before starting work on a new feature, bug fix, or significant refactor, open an issue in the repository so the work can be tracked and discussed.

### Using Standard Issue Templates

* **Always use the provided templates:** When clicking **New issue**, select the appropriate standard template provided by the repository (such as **Bug Report**, **Feature Request**, or **Task / Maintenance**). Avoid opening blank issues unless none of the templates apply.
* **Complete all required fields:** Fill out every section of the template clearly—including steps to reproduce and environment details for bugs, or motivation and expected behavior for features.
* **Link issues to Pull Requests:** Reference the corresponding issue in your Pull Request description using GitHub closing keywords (e.g., `Closes #42` or `Fixes #42`) so the issue is automatically closed once the PR is merged.

## 4. Git Workflow, Branch Naming & Release Please

This repository uses **Release Please** to automate Semantic Versioning (`MAJOR.MINOR.PATCH`), changelog generation (`CHANGELOG.md`), and Git tagging. For automation to work reliably, follow these branch, review, and commit conventions.

### Branch Naming Conventions

Create a new branch from `main` for every change using the format `<type>/<short-kebab-description>`:

| Prefix | Purpose | Example |
| :--- | :--- | :--- |
| `feat/` | New feature or capability | `feat/osm-extension` |
| `fix/` | Bug fix or patch | `fix/mixed-geometry-crash` |
| `docs/` | Documentation-only changes | `docs/code-guidelines` |
| `refactor/` | Code restructuring without behavior changes | `refactor/vector-engine` |
| `test/` | Adding or updating tests | `test/osm-cube-units` |
| `chore/` | Maintenance, dependencies, or tooling | `chore/update-dependencies` |
| `ci/` | GitHub Actions and CI/CD workflows | `ci/auto-merge-releases` |

> **Note:** Branches prefixed with `release-please--` (such as `release-please--branches--main`) are automatically managed by Release Please. Do not modify or delete them manually.

### Pull Request Titles & Conventional Commits

Release Please determines the next version bump by reading commit messages on `main`. Every Pull Request title **must** follow the [Conventional Commits](https://www.conventionalcommits.org/) specification:

```text
<type>(optional-scope): <short description>
```

| Prefix | Version Bump | Example PR Title |
| :--- | :--- | :--- |
| `fix:` | **PATCH** (`1.0.0` → `1.0.1`) | `fix: handle empty geometry collections in vectorCube` |
| `feat:` | **MINOR** (`1.0.0` → `1.1.0`) | `feat: allow mixed geometry processing in OSM extension` |
| `feat!:` or `fix!:` | **MAJOR** (`1.0.0` → `2.0.0`) | `feat!: drop support for legacy v1 pipeline schema` |
| `docs:`, `chore:`, `refactor:`, `test:`, `ci:` | **None** (no release triggered) | `docs: add NumPy docstring and branch guidelines` |

### Code Review, Merging & Automated Releases

1. **Minimum of 1 approving reviewer required:** Every branch targeting `main` must be reviewed and approved by **at least 1 reviewer** before merging is allowed. Direct pushes to `main` are not permitted.
2. **Pass all required checks:** Ensure all automated CI checks—including the PR title linter and test suite—pass before requesting or finalizing a merge.
3. **Always use "Squash and merge"** when merging a Pull Request into `main`. This ensures the validated PR title becomes the single commit message on `main` that Release Please parses.
4. **Keep the PR title descriptive**, as it is copied directly into `CHANGELOG.md` under **Features** or **Bug Fixes**.
5. **Automated release:** Once merged into `main`, the **Release Please** GitHub Action automatically calculates the next version, updates `version.txt` and `CHANGELOG.md`, tags `main`, and publishes a new GitHub Release.
