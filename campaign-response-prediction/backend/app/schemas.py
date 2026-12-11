from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, field_validator

Job = Literal[
    "admin.", "blue-collar", "entrepreneur", "housemaid", "management",
    "retired", "self-employed", "services", "student", "technician",
    "unemployed", "unknown"
]
Marital = Literal["divorced", "married", "single", "unknown"]
Education = Literal["primary", "secondary", "tertiary", "unknown"]
YesNoUnknown = Literal["no", "yes", "unknown"]
Contact = Literal["cellular", "telephone", "unknown"]
Month = Literal["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
Poutcome = Literal["failure", "other", "success", "unknown"]

class ClientFeatures(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    age: int = Field(ge=18, le=120, description="Client age in years")
    job: Job
    marital: Marital
    education: Education
    default: YesNoUnknown
    housing: YesNoUnknown
    loan: YesNoUnknown
    contact: Contact
    month: Month
    day: int = Field(ge=1, le=31)
    campaign: int = Field(ge=1, le=1000, description="Contacts performed during this campaign")
    pdays: int = Field(ge=-1, le=9999, description="-1 means the client was not previously contacted")
    previous: int = Field(ge=0, le=1000)
    poutcome: Poutcome

    @field_validator("pdays")
    @classmethod
    def validate_pdays(cls, value: int) -> int:
        if value < -1:
            raise ValueError("pdays must be -1 (not previously contacted) or a non-negative number")
        return value

class BatchPredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    clients: list[ClientFeatures] = Field(min_length=1, max_length=500)

class PredictionResponse(BaseModel):
    prediction: Literal["yes", "no"]
    subscribed: bool
    probabilities: dict[Literal["yes", "no"], float]
    model_version: str

class BatchPredictionResponse(BaseModel):
    predictions: list[PredictionResponse]
    count: int
    model_version: str
