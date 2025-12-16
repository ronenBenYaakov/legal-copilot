from typing import List
from pydantic import BaseModel, Field

class KGEntity(BaseModel):
    key: str = Field(..., description="Stable key, e.g. 'Jurisdiction:Maryland'")
    name: str
    entity_type: str = Field(
        ...,
        description="Jurisdiction, Concept, Law, Party, Process, Deadline, Document",
    )
    aliases: List[str] = []

class KGRelation(BaseModel):
    source_key: str
    rel_type: str = Field(
        ...,
        description="APPLIES_IN, RELATES_TO, REQUIRES, DEFINES, ALLOWS, PROHIBITS, HAS_DEADLINE, MENTIONS",
    )
    target_key: str
    modality: str = Field(description="requires, may, often, unclear")
    confidence: float = Field(..., ge=0.0, le=1.0)
    evidence: str

class KGExtraction(BaseModel):
    entities: List[KGEntity]
    relations: List[KGRelation]
