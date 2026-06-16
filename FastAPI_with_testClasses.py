from pydantic import BaseModel, Field
from fastapi import FastAPI, Depends, HTTPException, status
from typing import Annotated
from tenacity import (AsyncRetrying,
                      RetryError,
                      retry_if_exception_type,
                      stop_after_attempt,
                      wait_exponential_jitter)
from fastapi.testclient import TestClient

class LLMError(Exception):
    "test"

class LLMNetworkError(LLMError):
    "test"

class LLMRequestError(LLMError):
    "test"

class QueryRequest(BaseModel):
    question: str = Field(..., max_length=2000, min_length=1)
    session_id: str|None = Field(default=None)

class QueryResponse(BaseModel):
    answer: str
    session_id: str | None

class MockLLMClient():
    async def complete(self, question:str):
        return f"answer id: {question}"
    
def get_llm_client() -> MockLLMClient:
    return MockLLMClient()

app = FastAPI()

@app.post("/answer", response_model=QueryResponse)
async def answer(req: QueryRequest, llm: Annotated[MockLLMClient, Depends(get_llm_client)]):
    try:
        async for attempt in AsyncRetrying(stop=stop_after_attempt(3), #stop after 3 attempts
                                        wait=wait_exponential_jitter(initial=1.0, max=5.0), #wait time in between reattempts
                                        retry=retry_if_exception_type(LLMNetworkError),#retry only for this exception
                                        reraise=True):#after all the attempts are failed, we want to reraise our original error
            with attempt:
                ans = await llm.complete(req.question)
    except RetryError as e: #if all three attempts fail it will throw error and come to except 
        raise e.last_attempt.exception()    

    return QueryResponse(answer=ans, session_id=req.session_id)

@app.exception_handler(LLMNetworkError)
async def NetworkExceptionHandler(request, exc):
    raise HTTPException(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        detail = f"Error: {exc}"
    )

@app.exception_handler(LLMRequestError)
async def RequestExceptionHandler(request, exc):
    raise HTTPException(
        status_code=status.HTTP_400_BAD_REQUEST,
        detail = f"Error: {exc}"
    )

class FailMockLLMClient():
    def __init__(self, fail_with):
        self.fail_with = fail_with
        self.call_count = 0
    async def complete(self, question: str):
        self.call_count +=1
        raise self.fail_with("simulated failure")

client = TestClient(app)
def test_happe_path(): #happy path
    resp = client.post('/answer', json={"question": "Who AM I?"})
    assert resp.status_code == 200
    assert "answer" in resp.json()

def test_empty_question(): #test empty question string
    resp = client.post('/answer', json={})
    assert resp.status_code == 422

def test_question_too_long():
    s = 'a' * 2001
    resp = client.post('/answer', json = {"question": s})
    assert resp.status_code == 422

def test_retries():
    failing_client = FailMockLLMClient(fail_with=LLMNetworkError)
    app.dependency_overrides[get_llm_client] = lambda: failing_client
    resp = client.post('/answer', json={"question": "Who AM I?"})
    assert resp.status_code == 500
    assert failing_client.call_count == 2
    app.dependency_overrides.clear()

def test_bad_request_error():
    failing_client = FailMockLLMClient(fail_with=LLMRequestError)
    app.dependency_overrides[get_llm_client] = lambda: failing_client
    resp = client.post('/answer', json={"question": "Who AM I?"})
    assert resp.status_code == 400
    assert failing_client.call_count == 1
    app.dependency_overrides.clear()
