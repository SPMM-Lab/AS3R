# AS3R Package Interface

## 1. Overview

The `__init__.py` module defines the top-level interface of the AS3R Python package.

Its main responsibilities are:

- Package version management.
- Public API exposure.
- Package initialization.
- Definition of public package symbols.

It allows users to access commonly used AS3R functions and result classes directly from the package root without importing their internal implementation modules.

**Implementation:** `src/as3r/__init__.py`

**Category:** Package Interface / Software Architecture

## 2. Package Description

The module defines the package docstring:

```python
"""AS3R: AFM-SEM Multimodal 3D Surface Reconstruction."""
```

This provides a concise description of the AS3R package.

## 3. Version Management

AS3R uses Python's `importlib.metadata` module to retrieve its installed distribution version.

```python
from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("as3r")
except PackageNotFoundError:
    __version__ = "0+unknown"
```

The version is obtained from the installed package metadata.

The fallback value `0+unknown` is used when the distribution metadata cannot be found.

This approach avoids manually maintaining the package version in multiple locations.

## 4. Public API Exports

The module re-exports four public objects from `as3r.api`:

| Symbol | Type | Description |
|---|---|---|
| `PairRegistrationResult` | Dataclass | Stores AFM–SEM registration results |
| `ReconstructionResult` | Dataclass | Stores reconstruction and fusion results |
| `register_pair` | Function | High-level AFM–SEM registration interface |
| `reconstruct_pair` | Function | High-level reconstruction and texture mapping interface |

These exports allow users to import the main AS3R functionality directly from the package root.

For example:

```python
from as3r import register_pair, reconstruct_pair
```

Instead of:

```python
from as3r.api import register_pair, reconstruct_pair
```

## 5. Public Symbols

The module defines:

```python
__all__ = [
    "__version__",
    "PairRegistrationResult",
    "ReconstructionResult",
    "register_pair",
    "reconstruct_pair",
]
```

`__all__` specifies the names exposed by wildcard imports:

```python
from as3r import *
```

It identifies the intended public symbols of the package.

It does not prevent users from importing other internal modules explicitly.

## 6. Usage Examples

### 6.1 Check Package Version

```python
import as3r

print(as3r.__version__)
```

### 6.2 Import Registration Interface

```python
from as3r import register_pair
```

### 6.3 Import Reconstruction Interface

```python
from as3r import reconstruct_pair
```

### 6.4 Import Result Classes

```python
from as3r import (
    PairRegistrationResult,
    ReconstructionResult,
)
```

## 7. Design Advantages

- Provides a simple package-level import interface.
- Hides internal module organization from ordinary users.
- Centralizes public API definitions.
- Provides automatic version retrieval.
- Defines an explicit list of public symbols.
- Makes the package easier to use and maintain.

## 8. Limitations

- Public API exports are currently maintained manually.
- Adding new public functions requires updating `__init__.py`.
- Importing the package also imports `as3r.api` and its top-level dependencies.
- The version fallback does not identify the actual development commit.

## 9. Implementation Provenance

This module is an AS3R-specific implementation of Python package initialization and public API management.

It uses Python standard library functionality, including:

- `importlib.metadata`
- `PackageNotFoundError`

No scientific registration, reconstruction, or fusion algorithms are implemented in this module.

## 10. Related Modules

- `src/as3r/api.py`
- `pyproject.toml`
- `src/as3r/__main__.py`