from core.langchain_core.prompts import ChatPromptTemplate

from prompts import (
    ANSWER_GENERATOR_SYSTEM,
    ANSWER_GENERATOR_WITH_CONTEXT,
    CONTEXT_GRADER_FS_SYSTEM,
    CONTEXT_GRADER_LLM_JUDGE,
    QUERY_REWRITER_Q2E_ZS,
    QUERY_REWRITER_SYSTEM,
    ROUTER_SYSTEM,
    ROUTER_WITH_CONTEXT,
)

router_prompt = ChatPromptTemplate(
    [("system", ROUTER_SYSTEM), ("human", ROUTER_WITH_CONTEXT)]
)

query_rewriter_prompt = ChatPromptTemplate(
    [("system", QUERY_REWRITER_SYSTEM), ("human", QUERY_REWRITER_Q2E_ZS)]
)

context_grader_prompt = ChatPromptTemplate(
    [("system", CONTEXT_GRADER_FS_SYSTEM), ("human", CONTEXT_GRADER_LLM_JUDGE)]
)

answer_generator_prompt = ChatPromptTemplate(
    [("system", ANSWER_GENERATOR_SYSTEM), ("human", ANSWER_GENERATOR_WITH_CONTEXT)]
)
