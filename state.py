# state.py
import operator
from typing import List, Optional, Dict, Any, Annotated
from pydantic import BaseModel, Field
from datetime import datetime


# --------------------------------------------------
# Core Transaction That Triggered the Investigation
# --------------------------------------------------

class Transaction(BaseModel):
    transaction_id: str
    user_id: str
    amount: float
    currency: str
    merchant: str
    location: str
    timestamp: datetime


# --------------------------------------------------
# Customer Profile (Fetched Internally)
# --------------------------------------------------

class UserProfile(BaseModel):
    user_id: str
    name: str
    home_country: str
    risk_score: Optional[float] = None


# --------------------------------------------------
# Append-Only Evidence Collected by Agents
# These are intentionally LISTS so we never overwrite history.
# LangGraph reducers will APPEND to these.
# --------------------------------------------------

class InternalEvidence(BaseModel):
    travel_history: Annotated[List[str], operator.add] = Field(default_factory=list)
    spending_patterns: Annotated[List[str], operator.add] = Field(default_factory=list)
    account_flags: Annotated[List[str], operator.add] = Field(default_factory=list)


class ExternalEvidence(BaseModel):
    merchant_reputation: Annotated[List[str], operator.add] = Field(default_factory=list)
    web_findings: Annotated[List[str], operator.add] = Field(default_factory=list)
    sanctions_hits: Annotated[List[str], operator.add] = Field(default_factory=list)


class HistoricalCaseEvidence(BaseModel):
    similar_cases: List[str] = Field(default_factory=list)
    past_outcomes: List[str] = Field(default_factory=list)


# --------------------------------------------------
# Governance / Policy Monitoring (AI Safety Layer)
# --------------------------------------------------

class PolicyCheck(BaseModel):
    violations: List[str] = Field(default_factory=list)
    review_required: bool = False


# --------------------------------------------------
# Final Risk Decision (Produced by Judge Agent)
# --------------------------------------------------

class RiskAssessment(BaseModel):
    decision: Optional[str] = None  # Legitimate | Suspicious | Escalate
    confidence_score: Optional[float] = None
    reasoning: List[str] = Field(default_factory=list)
    recommended_action: Optional[str] = None


# --------------------------------------------------
# Structured Suspicious Activity Report (SAR)
# This MUST be machine-readable for compliance export.
# --------------------------------------------------

class StructuredSAR(BaseModel):
    case_summary: Optional[str] = None
    risk_factors: List[str] = Field(default_factory=list)
    supporting_evidence: List[str] = Field(default_factory=list)
    regulatory_tags: List[str] = Field(default_factory=list)
    generated_at: Optional[datetime] = None


# --------------------------------------------------
# MASTER STATE OBJECT — This Is What LangGraph Passes Around
# --------------------------------------------------

class SentinelState(BaseModel):
    """
    The shared investigation 'case file' that every agent reads and updates.
    This object is checkpointed by LangGraph for replay & audit.
    """

    # ---- Case Metadata ----
    case_id: str
    created_at: datetime = Field(default_factory=datetime.utcnow)
    regulatory_mode: str = "STRICT"  # STRICT | OPERATIONAL

    # ---- Trigger Event ----
    alert_reason: str
    transaction: Transaction

    # ---- Enriched Data ----
    user_profile: Optional[UserProfile] = None

    internal_evidence: InternalEvidence = Field(default_factory=InternalEvidence)
    external_evidence: ExternalEvidence = Field(default_factory=ExternalEvidence)
    historical_evidence: HistoricalCaseEvidence = Field(default_factory=HistoricalCaseEvidence)

    # ---- Governance ----
    policy_check: PolicyCheck = Field(default_factory=PolicyCheck)

    # ---- Final Decision ----
    risk_assessment: RiskAssessment = Field(default_factory=RiskAssessment)
    structured_sar: StructuredSAR = Field(default_factory=StructuredSAR)

    # ---- Immutable Audit Trail ----
    audit_log: List[Dict[str, Any]] = Field(default_factory=list)

    # --------------------------------------------------
    # Audit Logging Helper (Used by Every Agent)
    # --------------------------------------------------

    def log_event(self, actor: str, action: str, details: str):
        """
        Append a traceable audit record.
        This is REQUIRED for financial AI explainability.
        """
        self.audit_log.append({
            "timestamp": datetime.utcnow().isoformat(),
            "actor": actor,
            "action": action,
            "details": details
        })
