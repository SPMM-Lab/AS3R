from __future__ import annotations

import sys
import unittest

from io import StringIO
from contextlib import redirect_stdout, redirect_stderr
from unittest.mock import patch

from as3r import __version__

from as3r.__main__ import (
    COMMAND_MODULES,
    build_parser,
    main,
)


class TestAS3RCLI(unittest.TestCase):
    """
    Unit tests for AS3R command-line interface.
    """

    # ==========================================
    # Test 1: Argument parser
    # ==========================================

    def test_build_parser(self):

        parser = build_parser()

        self.assertEqual(
            parser.prog,
            "as3r",
        )

        args = parser.parse_args([
            "register"
        ])

        self.assertEqual(
            args.command,
            "register",
        )

        args = parser.parse_args([
            "pipeline"
        ])

        self.assertEqual(
            args.command,
            "pipeline",
        )

    # ==========================================
    # Test 2: Version output
    # ==========================================

    def test_version_output(self):

        output = StringIO()

        with redirect_stdout(output):

            with self.assertRaises(SystemExit) as context:

                main([
                    "--version"
                ])

        self.assertEqual(
            context.exception.code,
            0,
        )

        self.assertIn(
            __version__,
            output.getvalue(),
        )

        self.assertIn(
            "as3r",
            output.getvalue(),
        )

    # ==========================================
    # Test 3: Help output
    # ==========================================

    def test_help_output(self):

        output = StringIO()

        with redirect_stdout(output):

            with self.assertRaises(SystemExit) as context:

                main([
                    "--help"
                ])

        self.assertEqual(
            context.exception.code,
            0,
        )

        help_text = output.getvalue()

        self.assertIn(
            "register",
            help_text,
        )

        self.assertIn(
            "pipeline",
            help_text,
        )

    # ==========================================
    # Test 4: No command
    # ==========================================

    def test_no_command_prints_help(self):

        output = StringIO()

        with redirect_stdout(output):

            exit_code = main([])

        self.assertEqual(
            exit_code,
            0,
        )

        help_text = output.getvalue()

        self.assertIn(
            "usage:",
            help_text,
        )

        self.assertIn(
            "register",
            help_text,
        )

        self.assertIn(
            "pipeline",
            help_text,
        )

    # ==========================================
    # Test 5: Register command dispatch
    # ==========================================

    @patch("as3r.__main__.runpy.run_module")
    def test_register_command_dispatch(
        self,
        mock_run_module,
    ):

        exit_code = main([
            "register"
        ])

        self.assertEqual(
            exit_code,
            0,
        )

        mock_run_module.assert_called_once_with(
            COMMAND_MODULES["register"],
            run_name="__main__",
            alter_sys=True,
        )

    # ==========================================
    # Test 6: Pipeline command dispatch
    # ==========================================

    @patch("as3r.__main__.runpy.run_module")
    def test_pipeline_command_dispatch(
        self,
        mock_run_module,
    ):

        exit_code = main([
            "pipeline"
        ])

        self.assertEqual(
            exit_code,
            0,
        )

        mock_run_module.assert_called_once_with(
            COMMAND_MODULES["pipeline"],
            run_name="__main__",
            alter_sys=True,
        )

    # ==========================================
    # Test 7: Restore sys.argv
    # ==========================================

    @patch("as3r.__main__.runpy.run_module")
    def test_sys_argv_restored(
        self,
        mock_run_module,
    ):

        original_argv = sys.argv.copy()

        main([
            "register"
        ])

        self.assertEqual(
            sys.argv,
            original_argv,
        )

    # ==========================================
    # Test 8: Invalid command
    # ==========================================

    def test_invalid_command(self):

        error_output = StringIO()

        with redirect_stderr(error_output):

            with self.assertRaises(SystemExit) as context:

                main([
                    "invalid_command"
                ])

        self.assertEqual(
            context.exception.code,
            2,
        )

        self.assertIn(
            "invalid choice",
            error_output.getvalue(),
        )


if __name__ == "__main__":

    unittest.main()