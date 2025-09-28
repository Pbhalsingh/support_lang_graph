from pydantic import BaseModel, ConfigDict
from typing import Optional, List, Literal

class AlertResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    isError: bool
    errorType: Optional[str] = None
    severity: Optional[Literal["Low", "Medium", "High", "Critical"]] = None
    errorMessage: Optional[str] = None

class EmailMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")
    subject: Optional[str]
    from_email: Optional[str]
    to_email: Optional[str]
    body: Optional[str]

class DebugResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    errorMessage: Optional[str] = None
    codeContext: Optional[str] = None
    likelyCause: Optional[str] = None
    suggestedFix: Optional[str] = None
    additionalNotes: Optional[str] = None

class ErrorEmailSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")
    email_message: EmailMessage
    classification_result: AlertResult
    code_context: Optional[str] = None 
    debugging_analysis: Optional[DebugResult] = None

class PlannerOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    emails_processed: int
    error_emails: List[ErrorEmailSummary]
    summary: str
