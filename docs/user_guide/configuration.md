# AS3R Configuration and Storage Management

## 1. Overview

AS3R provides a centralized configuration module for managing project paths and experimental data directories.

The configuration system separates the following directories:

- Project source code.
- Original experimental data.
- Processed experimental data.
- Experimental outputs.

It also provides directory validation, path resolution, and automatic creation of writable directories.

**Implementation:** `src/as3r/config.py`

**Category:** Configuration / Infrastructure

## 2. Default Directory Structure

The default storage root is:

```text
/workspace/storage
```

The default directory structure is:

```text
/workspace/
│
├── AS3R/
│
└── storage/
    │
    ├── data/
    │
    ├── processed/
    │
    └── outputs/
```

The directories have the following responsibilities:

| Directory | Description |
|---|---|
| `project_root` | AS3R source project directory |
| `storage_root` | Root directory for research data |
| `data_dir` | Original experimental data |
| `processed_dir` | Processed experimental data |
| `outputs_dir` | Experimental results |

Original experimental data are intentionally separated from source code and generated outputs.

## 3. Environment Variables

AS3R supports four environment variables for configuring storage paths.

| Environment Variable | Default Value |
|---|---|
| `AS3R_STORAGE_ROOT` | `/workspace/storage` |
| `AS3R_DATA_DIR` | `storage_root/data` |
| `AS3R_PROCESSED_DIR` | `storage_root/processed` |
| `AS3R_OUTPUTS_DIR` | `storage_root/outputs` |

If an environment variable is defined, its value takes precedence over the corresponding default path.

Individual directories can be configured independently.

For example:

```yaml
environment:
  AS3R_STORAGE_ROOT: /workspace/storage
  AS3R_DATA_DIR: /workspace/storage/data
  AS3R_PROCESSED_DIR: /workspace/storage/processed
  AS3R_OUTPUTS_DIR: /workspace/storage/outputs
```

## 4. Configuration Data Structure

### 4.1 AS3RConfig

AS3R uses a frozen Python dataclass to store the project configuration.

The main attributes are:

| Attribute | Description |
|---|---|
| `project_root` | Absolute project root path |
| `storage_root` | Research data storage root |
| `data_dir` | Original experimental data directory |
| `processed_dir` | Processed data directory |
| `outputs_dir` | Experimental output directory |

The `frozen=True` option prevents direct reassignment of configuration attributes after initialization.

## 5. Path Utilities

### 5.1 _resolve_path()

Resolves a directory path using an environment variable.

If the environment variable is defined, its value is expanded and converted into an absolute path.

Otherwise, the supplied default path is used.

### 5.2 _is_within()

Checks whether one path is equal to or located inside another path.

The function uses Python's `Path.relative_to()` method.

### 5.3 _paths_overlap()

Checks whether two directory paths overlap.

Two paths are considered overlapping when either path is equal to or located inside the other.

This utility is used to prevent raw data, processed data, and output directories from sharing overlapping directory trees.

## 6. Directory Validation

### 6.1 validate_layout()

Validates the separation of the three data directories.

The following directory relationships are prohibited:

- Raw data overlapping with processed data.
- Raw data overlapping with experimental outputs.
- Processed data overlapping with experimental outputs.

A `ValueError` is raised when overlapping paths are detected.

The validation does not require all three directories to be located inside `storage_root`.

### 6.2 validate_data_dir()

Checks whether the original data directory:

- Exists.
- Is a directory rather than a regular file.

This method does not create, modify, or write to original experimental data.

### 6.3 ensure_output_dirs()

Creates the following directories when necessary:

- `processed_dir`
- `outputs_dir`

The implementation uses:

```python
Path.mkdir(
    parents=True,
    exist_ok=True,
)
```

The original data directory is intentionally excluded from automatic creation.

## 7. Configuration Serialization

### 7.1 to_dict()

Converts the configuration object into a dictionary containing string representations of all configured paths.

This allows configuration information to be included in JSON metadata or other experiment records.

Example:

```python
from as3r.config import get_config

config = get_config()

config_dict = config.to_dict()

print(config_dict)
```

## 8. Loading Configuration

### 8.1 get_config()

The `get_config()` function is the main public configuration entry point.

Its workflow consists of:

1. Determine the project root from the current module location.
2. Resolve the storage root.
3. Resolve the original data directory.
4. Resolve the processed data directory.
5. Resolve the output directory.
6. Construct an `AS3RConfig` instance.
7. Validate directory separation.
8. Return the configuration object.

The function does not automatically create directories or verify that the original data directory exists.

## 9. Usage Example

```python
from as3r.config import get_config

# Load configuration.
config = get_config()

# Display configured paths.
print("Project root:", config.project_root)
print("Storage root:", config.storage_root)
print("Raw data:", config.data_dir)
print("Processed data:", config.processed_dir)
print("Outputs:", config.outputs_dir)

# Validate the original data directory.
config.validate_data_dir()

# Create writable directories.
config.ensure_output_dirs()

# Convert configuration into a dictionary.
config_dict = config.to_dict()
```

## 10. Advantages

- Centralizes project path configuration.
- Separates source code from experimental data.
- Supports environment-based path customization.
- Prevents overlapping raw, processed, and output directories.
- Avoids automatic modification of original experimental data.
- Automatically creates writable directories.
- Provides serializable configuration information.
- Uses standard Python libraries without additional dependencies.

## 11. Limitations

- The default storage root is configured for the current container environment.
- Configuration is loaded from environment variables rather than external configuration files.
- Directory validation does not check filesystem permissions.
- Directory validation does not enforce that all storage paths are located inside `storage_root`.
- Raw data directory existence must be checked separately.
- Read-only access to raw data is not enforced by this module.

## 12. Implementation Provenance

This module is an AS3R-specific implementation of centralized project configuration and storage management.

It uses Python standard library components:

- `os` for environment variable access.
- `pathlib` for filesystem path management.
- `dataclasses` for structured configuration objects.

Directory separation validation, configuration loading, and storage management are implemented within AS3R.

No external scientific algorithm or third-party configuration framework is incorporated.