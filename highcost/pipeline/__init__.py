"""High-cost prediction pipeline.

Phase 1 (training):  data -> features -> train -> evaluate
Phase 2 (inference): predict (+ app/risk_simulator.py)
features.py is shared by both phases.
"""
