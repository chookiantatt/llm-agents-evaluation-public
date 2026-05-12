from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import BaseOutputParser


class ContextGraderOutputParser(BaseOutputParser):
    valid_tokens: list = ["<yes>", "<no>"]

    def parse(self, output: str) -> str:
        relevances = [token for token in output.split() if token in self.valid_tokens]
        if len(relevances) == 0:
            raise OutputParserException(
                "Context Grader did not provide <yes> or <no> grade."
            )
        else:
            return relevances[-1]

    def _type(self) -> str:
        return "context_grader_output_parser"


class QueryRewriterOutputParser(BaseOutputParser):
    word_limit: int = 250  # Acceptable limit
    word_max_limit: int = 300  # Unacceptable

    def parse(self, output: str) -> str:
        word_estimate = len(output.split())
        if word_estimate > self.word_limit:
            if word_estimate < self.word_max_limit:
                return output[: self.word_limit]
            else:
                raise OutputParserException(
                    f"Query Rewriter output {word_estimate} words, exceeding word limit of {self.word_limit}"
                )
        else:
            return output

    def _type() -> str:
        return "query_rewriter_output_parser"


class QueryRewriterQ2DOutputParser(QueryRewriterOutputParser):
    def _type() -> str:
        return "query_rewriter_q2d_output_parser"


class QueryRewriterQ2QOutputParser(QueryRewriterOutputParser):
    def _type() -> str:
        return "query_rewriter_q2q_output_parser"


class QueryRewriterCoTOutputParser(QueryRewriterOutputParser):
    categories: list = ["key issues", "possible causes", "required information"]

    def parse(self, output: str) -> str:
        output_str = output.lower()
        word_estimate = len(output.split())
        if any([cat not in output_str for cat in self.categories]):
            raise OutputParserException("Query Rewriter did not follow CoT categories.")
        elif word_estimate > self.word_limit:
            if word_estimate < self.word_max_limit:
                return output[: self.word_limit]
            else:
                raise OutputParserException(
                    f"Query Rewriter output {word_estimate} words, exceeding word limit of {self.word_limit}"
                )
        else:
            return output

    def _type() -> str:
        return "query_rewriter_cot_output_parser"


class QueryRewriterQ2EOutputParser(QueryRewriterOutputParser):
    keyword_limit: int = 25  # Acceptable limit
    keyword_max_limit: int = 35  # Unacceptable
    keyword_char_limit: int = 40

    def parse(self, output: str) -> str:
        keywords = output.split(";")
        keywords = [
            keyword for keyword in keywords if len(keyword) < self.keyword_char_limit
        ]
        output = ";".join(keywords)

        keyword_estimate = len(output.split(";"))
        if keyword_estimate > self.keyword_limit:
            if keyword_estimate < self.keyword_max_limit:
                return ";".join(output.split(";")[: self.keyword_limit])
            else:
                raise OutputParserException(
                    f"Query Rewriter exceeded keyword limit of {self.keyword_limit}"
                )
        else:
            return output

    def _type() -> str:
        return "query_rewriter_q2e_output_parser"


class AnswerGeneratorOutputParser(BaseOutputParser):
    word_limit: int = 250  # Acceptable limit
    word_max_limit: int = 300  # Unacceptable

    def parse(self, output: str) -> str:
        word_estimate = len(output.split())
        if word_estimate > self.word_limit:
            if word_estimate < self.word_max_limit:
                return output[: self.word_limit]
            else:
                raise OutputParserException(
                    f"Answer Generator output {word_estimate} words, exceeding word limit of {self.word_limit}"
                )
        else:
            return output

    def _type() -> str:
        return "answer_generator_output_parser"


class RouterOutputParser(BaseOutputParser):
    valid_tools: list = ["incident_solution_matching", "solution_solution_matching"]

    def parse(self, output: str) -> str:
        tools = [token for token in output.split() if token in self.valid_tools]
        if len(tools) == 0:
            raise OutputParserException("Router did not provide valid tool name.")
        else:
            return tools[-1]

    def _type() -> str:
        return "router_output_parser"
