"""Making the conversation fit the model's window.

The modules of this package import from each other, so this file imports none of
them: a name is imported from the module that defines it. Re-exporting here would
run every module on the first import of any of them, and the lightest one
(``estimation``) is imported by every context manager.
"""
