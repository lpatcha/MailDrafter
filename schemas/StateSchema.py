from pickle import DICT
from pydantic import BaseModel
from typing import Optional, Dict, Any, List

class StateSchema(BaseModel):
    description: str = ""
    context: List[Dict[str, Any]] = [] # Assuming context is a list of dictionaries
    output: Optional[Dict[str,Any]] = None
    job_id: Optional[str] = None
    role_type: str = ""
    recruiter_name: str = ""
    # Add other fields as needed
    class Config:
        extra = "allow"
