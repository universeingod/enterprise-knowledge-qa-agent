from pydantic import BaseModel

class AskRequest(BaseModel):
    query : str
    session_id : str | None = None

class AskResponse(BaseModel):
    answer : str
    sources : list[dict]
