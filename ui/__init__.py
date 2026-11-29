"""Minimalist Clinical Editorial UI package for Project Aegis."""
from .theme import PALETTE, inject_styles
from .data import load_all_results

__all__ = ["PALETTE", "inject_styles", "load_all_results"]
