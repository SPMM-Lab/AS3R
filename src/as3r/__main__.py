"""Command-line entry point for AS3R."""

import argparse
import runpy
import sys

from collections.abc import Sequence

from . import __version__


# ==========================================
# Command Configuration
# ==========================================

COMMAND_MODULES = {
    "register": "as3r.scripts.register_pair",
    "pipeline": "as3r.scripts.run_pipeline",
}


# ==========================================
# Argument Parser
# ==========================================

def build_parser() -> argparse.ArgumentParser:
    """
    Build the argument parser for AS3R.
    """

    parser = argparse.ArgumentParser(
        prog="as3r",
        description=(
            "AS3R: AFM-SEM Multimodal 3D Surface Reconstruction."
        ),
        epilog=(
            "AS3R is currently under development. "
            "More commands will be added in future releases."
        ),
    )

    # Version argument.

    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
        help="Show the AS3R version and exit.",
    )

    # Subcommands.

    subparsers = parser.add_subparsers(
        dest="command",
        metavar="{register,pipeline}",
    )

    # Registration command.

    subparsers.add_parser(
        "register",
        help="Register an AFM image to a SEM image.",
        description=(
            "Perform manual landmark-based or VisMatch-based "
            "automatic registration between AFM and SEM images."
        ),
    )

    # Reconstruction pipeline command.

    subparsers.add_parser(
        "pipeline",
        help="Run the AFM-SEM reconstruction pipeline.",
        description=(
            "Reconstruct an AFM 3D surface and map SEM "
            "grayscale texture onto the AFM surface."
        ),
    )

    return parser


# ==========================================
# Command Dispatcher
# ==========================================

def run_command(command: str) -> int:
    """
    Execute the corresponding AS3R command module.

    Args:
        command: Command name.

    Returns:
        Exit status.
    """

    module_name = COMMAND_MODULES.get(command)

    if module_name is None:
        raise ValueError(
            f"Unknown AS3R command: {command}"
        )

    print(
        f"\nRunning AS3R command: {command}"
    )

    print(
        f"Module: {module_name}"
    )

    # Preserve the original command-line arguments.

    original_argv = sys.argv

    try:

        # The existing scripts currently use interactive input().
        # Do not pass the AS3R subcommand to those scripts.

        sys.argv = [module_name]

        # Execute the selected module.

        runpy.run_module(
            module_name,
            run_name="__main__",
            alter_sys=True,
        )

    finally:

        # Restore original command-line arguments.

        sys.argv = original_argv

    return 0


# ==========================================
# Main Entry Point
# ==========================================

def main(
    argv: Sequence[str] | None = None,
) -> int:
    """
    Run the AS3R command-line interface.
    """

    parser = build_parser()

    args = parser.parse_args(argv)

    # No command: display help.

    if args.command is None:

        parser.print_help()

        return 0

    # Execute selected command.

    return run_command(
        args.command
    )


# ==========================================
# Module Entry Point
# ==========================================

if __name__ == "__main__":

    raise SystemExit(main())