from pydantic import BaseModel, Field


class CaseQuery(BaseModel):
    query: str = Field(
        description="customer case query containing title and description"
    )


class Document(BaseModel):
    page_content: str = Field(
        description="content containing title, summary, resolution"
    )
    metadata: dict = Field(description="metadata containing document id")


class AgentFlowOutput(BaseModel):
    answer: str = Field("final answer provided by agent")
    documents: list[Document] = Field("list of recommended documents")
