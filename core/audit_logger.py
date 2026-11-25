"""
Audit Logger alias for backward compatibility.
"""
from core.distribution_shift import AuditLogger, DistributionShiftDetector

__all__ = ["AuditLogger", "DistributionShiftDetector"]
