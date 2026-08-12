from __future__ import annotations

import unittest
from pathlib import Path

import nbformat


PROJECT_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = PROJECT_ROOT / "notebooks" / "01_Integrated_Crop_Classification_UNRUN.ipynb"
RUNNED = PROJECT_ROOT / "notebooks" / "01_Integrated_Crop_Classification_RUNNED.ipynb"


class Direction1NotebookFinalTests(unittest.TestCase):
    def test_source_notebook_is_clean_and_has_stable_ids(self):
        notebook = nbformat.read(NOTEBOOK, as_version=4)
        self.assertEqual(len(notebook.cells), 26)
        self.assertEqual(len({cell["id"] for cell in notebook.cells}), len(notebook.cells))
        code_cells = [cell for cell in notebook.cells if cell.cell_type == "code"]
        self.assertEqual(len(code_cells), 13)
        self.assertTrue(all(cell.execution_count is None for cell in code_cells))
        self.assertTrue(all(not cell.outputs for cell in code_cells))
        self.assertIn("CROP_DIRECTION1_RUN_LONG", "\n".join(cell.source for cell in code_cells))

    def test_executed_notebook_has_matching_sources_and_no_errors(self):
        source = nbformat.read(NOTEBOOK, as_version=4)
        executed = nbformat.read(RUNNED, as_version=4)
        self.assertEqual([cell.source for cell in source.cells], [cell.source for cell in executed.cells])
        code_cells = [cell for cell in executed.cells if cell.cell_type == "code"]
        self.assertEqual([cell.execution_count for cell in code_cells], list(range(1, 14)))
        errors = [
            output
            for cell in code_cells
            for output in cell.outputs
            if output.output_type == "error"
        ]
        self.assertFalse(errors)


if __name__ == "__main__":
    unittest.main()
