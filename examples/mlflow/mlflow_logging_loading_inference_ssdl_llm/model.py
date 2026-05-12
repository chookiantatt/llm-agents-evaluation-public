import mlflow
from core.datalake_llm import DatalakeLLM
from core.output_parsers import QueryRewriterCoTOutputParser
from core.prompts import QUERY_REWRITER_SYSTEM, QUERY_REWRITER_CoT_ZS
from langchain_core.prompts import ChatPromptTemplate

qr_prompt = ChatPromptTemplate(
    [("system", QUERY_REWRITER_SYSTEM), ("human", QUERY_REWRITER_CoT_ZS)]
)

qr_llm = DatalakeLLM(
    model_path="gpt-4o", llm_service_plan="BTP-gpt-4o", max_tokens=5000
)

qr_parser = QueryRewriterCoTOutputParser()

qr = qr_prompt | qr_llm | qr_parser

mlflow.models.set_model(qr)
