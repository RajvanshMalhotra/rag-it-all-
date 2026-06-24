import os
from fastapi import Header, HTTPException


async def verify_api_key(x_api_key: str = Header(...)) -> None:
    expected = os.environ.get("RAG_API_KEY", "")
    if not expected:
        raise RuntimeError("RAG_API_KEY environment variable is not set")
    if x_api_key != expected:
        raise HTTPException(status_code=403, detail="Invalid API key")
