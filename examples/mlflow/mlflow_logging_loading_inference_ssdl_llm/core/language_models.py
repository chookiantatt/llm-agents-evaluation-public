from core.datalake_llm import DatalakeLLM

gpt_4o = DatalakeLLM(
    model_path="gpt-4o", llm_service_plan="BTP-gpt-4o", max_tokens=5000
)

llama_8b_instruct = DatalakeLLM(
    model_path="meta-llama/Llama-3.1-8B-Instruct",
    llm_service_plan="inHouse-Llama-3.1-8B-Instruct",
    max_tokens=5000,
)

llama_70b_instruct = DatalakeLLM(
    model_path="meta-llama/Llama-3.1-70B-Instruct",
    llm_service_plan="inHouse-Llama-3.1-70B-Instruct",
    max_tokens=5000,
)

mistral_7b_instruct = DatalakeLLM(
    model_path="mistralai/mistral-7B-Instruct-v0.3",
    llm_service_plan="inHouse-Mistral-7B-Instruct-v0.3",
    max_tokens=5000,
)
