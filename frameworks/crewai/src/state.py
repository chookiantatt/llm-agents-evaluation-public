from pydantic import BaseModel
from pydantic_types import Document


class AgentState(BaseModel):
    """
    Represents the state of the agent graph

    Attributes:
        - messages: list of messages
        - documents: current list of retrieved documents
        - pseudo_relevance_feedback_top3: current top 3 docs as string
        - query: current query
        - answer: current answer
        - customer_feedback: current feedback from customer
        - case_title: initial case title
        - case_description: initial case description
        - case_component: case component
        - case_product: case product
        - n_turns: number of turns with customer
        - prev_node: name of previous node
    """

    # messages: Annotated[Sequence[str], add_messages]
    messages: list[str] = []
    documents: list[Document] = []
    pseudo_relevance_feedback_top3: str = ""
    query: str = ""
    answer: str = ""
    initial_query: str = ""
    rewritten_query: str = ""
    customer_feedback: str = ""
    qid: str = ""
    case_title: str = ""
    case_description: str = ""
    clean_title: str = ""
    clean_description: str = ""
    clean_component: str = ""
    case_component: str = ""
    case_product: str = ""
    valid_solutions: list = []
    n_turns: int = 0
    prev_node: str = ""
