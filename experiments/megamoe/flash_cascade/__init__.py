"""Standalone Flash validation for the DeepEP source tree.

Adapted from mega_test 6bf1c8b (benchmark/flash_accuracy.py,
backend/flash_cascade.py and benchmark/flash_report.py).
Run flash_cascade.accuracy under torchrun, then summarize with flash_cascade.report.
"""
