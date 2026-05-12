from typing import Any

from crewai import TaskOutput


def context_grader_output_guardrail(
    output: TaskOutput,
) -> tuple[bool, Any]:

    output_str = output.raw

    valid_tokens = ["<yes>", "<no>"]

    relevances = [token for token in output_str.split() if token in valid_tokens]

    if len(relevances) == 0:
        return (False, {"error": "Context Grader did not provide <yes> or <no> grade."})
    else:
        return (True, relevances[-1])


def query_rewriter_output_guardrail(
    output: TaskOutput,
) -> tuple[bool, Any]:

    output_str = output.raw

    word_limit = 250  # Acceptable limit
    word_max_limit = 300  # Unacceptable

    word_estimate = len(output_str.split())
    if word_estimate > word_limit:
        if word_estimate < word_max_limit:
            return (True, output_str[:word_limit])
        else:
            return (
                False,
                {
                    "error": f"Query Rewriter output {word_estimate} words, exceeding word limit of {word_limit}"
                },
            )
    else:
        return (True, output_str)


def query_rewriter_q2d_output_guardrail(
    output: TaskOutput,
) -> tuple[bool, Any]:
    return query_rewriter_output_guardrail(output)


def query_rewriter_q2q_output_guardrail(
    output: TaskOutput,
) -> tuple[bool, Any]:
    return query_rewriter_output_guardrail(output)


def query_rewriter_cot_output_guardrail(
    output: TaskOutput,
) -> tuple[bool, Any]:

    output_str = output.raw

    categories = ["key issues", "possible causes", "required information"]
    word_limit = 250  # Acceptable limit
    word_max_limit = 300  # Unacceptable

    output_str = output_str.lower()
    word_estimate = len(output_str.split())
    if any([cat not in output_str for cat in categories]):
        return (False, {"error": "Query Rewriter did not follow CoT categories."})
    elif word_estimate > word_limit:
        if word_estimate < word_max_limit:
            return (True, output_str[:word_limit])
        else:
            return (
                False,
                {
                    "error": f"Query Rewriter output {word_estimate} words, exceeding word limit of {word_limit}"
                },
            )
    else:
        return (True, output_str)


def query_rewriter_q2e_output_guardrail(
    output: TaskOutput,
) -> tuple[bool, Any]:

    output_str = output.raw

    keyword_limit = 25  # Acceptable limit
    keyword_max_limit = 35  # Unacceptable limit
    keyword_char_limit = 40

    keywords = output_str.split(";")
    keywords = [keyword for keyword in keywords if len(keyword) < keyword_char_limit]
    output_str = ";".join(keywords)

    keyword_estimate = len(output_str.split(";"))
    if keyword_estimate > keyword_limit:
        if keyword_estimate < keyword_max_limit:
            return (True, ";".join(output_str.split(";")[:keyword_limit]))
        else:
            return (
                False,
                {"error": f"Query Rewriter exceeded keyword limit of {keyword_limit}"},
            )
    else:
        return (True, output_str)


def answer_generator_output_guardrail(
    output: TaskOutput,
) -> tuple[bool, Any]:

    output_str = output.raw

    word_limit = 250  # Acceptable limit
    word_max_limit = 300  # Unacceptable

    word_estimate = len(output_str.split())
    if word_estimate > word_limit:
        if word_estimate < word_max_limit:
            return (True, output_str[:word_limit])
        else:
            return (
                False,
                {
                    "error": f"Answer Generator output {word_estimate} words, exceeding word limit of {word_limit}"
                },
            )
    else:
        return (True, output_str)


def tool_router_output_guardrail(
    output: TaskOutput,
) -> tuple[bool, Any]:

    output_str = output.raw

    valid_tools = [
        "auto_response",
        "incident_solution_matching",
        "incident_solution_matching_rag",
    ]

    tools = [token for token in output_str.split() if token in valid_tools]

    if len(tools) == 0:
        return (False, {"error": "Tool Router did not provide valid tool name"})
    else:
        return (True, tools[-1])
