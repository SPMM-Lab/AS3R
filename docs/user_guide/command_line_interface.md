# AS3R Command-Line Interface

## 1. Overview

AS3R provides a command-line interface (CLI) for executing registration and reconstruction workflows without requiring users to write Python scripts.

The CLI provides command parsing, command dispatching, version information, and execution of internal Python modules.

**Implementation:** `src/as3r/__main__.py`

**Category:** User Guide / Command-Line Interface

## 2. Supported Commands

The current CLI supports two commands:

| Command | Module | Description |
|---|---|---|
| `register` | `as3r.scripts.register_pair` | Performs AFM–SEM registration |
| `pipeline` | `as3r.scripts.run_pipeline` | Runs the AFM–SEM processing pipeline |

Additional commands can be introduced as new algorithms and workflows are developed.

## 3. Command Configuration

The `COMMAND_MODULES` dictionary maps command names to their corresponding Python modules.

```python
COMMAND_MODULES = {
    "register": "as3r.scripts.register_pair",
    "pipeline": "as3r.scripts.run_pipeline",
}
```

This mapping separates command names from their implementation modules.

The CLI uses this mapping to determine which module should be executed.

## 4. Argument Parsing

### 4.1 build_parser()

The `build_parser()` function creates the main argument parser using Python's `argparse` module.

The parser provides:

- Program name and description.
- Version information.
- Registration subcommand.
- Reconstruction pipeline subcommand.
- Help information.

### 4.2 Version Information

The `--version` option displays the installed AS3R package version.

Example:

```bash
as3r --version
```

### 4.3 Subcommands

The CLI currently defines two subcommands:

```bash
as3r register
```

Performs manual landmark-based affine registration.

```bash
as3r pipeline
```

Executes the AFM–SEM processing pipeline.

The actual processing logic is implemented in the corresponding modules under `as3r.scripts`.

## 5. Command Dispatching

### 5.1 run_command()

The `run_command()` function executes the Python module associated with a selected command.

Its workflow consists of:

1. Retrieve the corresponding module name from `COMMAND_MODULES`.
2. Validate the requested command.
3. Display execution information.
4. Preserve the original command-line arguments.
5. Temporarily configure `sys.argv`.
6. Execute the selected module using `runpy.run_module()`.
7. Restore the original command-line arguments.
8. Return the execution status.

The internal scripts currently use interactive `input()` calls. Therefore, the CLI does not pass subcommand arguments to these modules.

### 5.2 Module Execution

The implementation uses:

```python
runpy.run_module(
    module_name,
    run_name="__main__",
    alter_sys=True,
)
```

This executes the selected Python module using Python's module execution mechanism.

The internal module is executed as the main program.

## 6. Main Entry Point

### 6.1 main()

The `main()` function coordinates the CLI workflow.

Its responsibilities are:

1. Build the argument parser.
2. Parse the supplied command-line arguments.
3. Display help when no command is specified.
4. Dispatch the selected command.
5. Return the execution status.

### 6.2 Module Entry Point

The following statement provides the executable module entry point:

```python
if __name__ == "__main__":
    raise SystemExit(main())
```

This allows AS3R to be executed using Python's module execution syntax:

```bash
python -m as3r
```

## 7. Usage Examples

### 7.1 Display Help

```bash
as3r --help
```

### 7.2 Display Version

```bash
as3r --version
```

### 7.3 Run Registration

```bash
as3r register
```

### 7.4 Run the Processing Pipeline

```bash
as3r pipeline
```

The same commands can be executed through Python's module interface:

```bash
python -m as3r --help

python -m as3r --version

python -m as3r register

python -m as3r pipeline
```

## 8. Design Advantages

- Provides a unified command-line interface.
- Separates command configuration from implementation modules.
- Uses Python standard library components.
- Supports modular command dispatching.
- Preserves the original command-line arguments.
- Provides package version information.
- Allows additional commands to be introduced as the project grows.

## 9. Limitations

- Current commands rely on interactive input.
- Subcommands do not yet expose configurable command-line arguments.
- Command definitions and module mappings are maintained separately.
- The current implementation supports only registration and pipeline execution.
- Command execution is not yet organized around a general algorithm plugin system.

## 10. Implementation Provenance

This module is an AS3R-specific implementation of command-line argument parsing and command dispatching.

It uses Python standard library components:

- `argparse` for command-line argument parsing.
- `runpy` for executing Python modules.
- `sys` for managing command-line execution state.
- `collections.abc.Sequence` for type annotations.

The command mapping and dispatching logic are implemented within AS3R.

No scientific registration, reconstruction, or fusion algorithms are implemented in this file.

## 11. Related Modules

- `src/as3r/__init__.py`
- `src/as3r/api.py`
- `src/as3r/scripts/register_pair.py`
- `src/as3r/scripts/run_pipeline.py`
- `pyproject.toml`