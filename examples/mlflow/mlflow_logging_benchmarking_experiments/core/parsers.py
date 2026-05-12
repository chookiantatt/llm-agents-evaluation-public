from core.output_parsers import (
    AnswerGeneratorOutputParser,
    ContextGraderOutputParser,
    QueryRewriterQ2EOutputParser,
    RouterOutputParser,
)

router_output_parser = RouterOutputParser()
query_rewriter_output_parser = QueryRewriterQ2EOutputParser()
context_grader_output_parser = ContextGraderOutputParser()
answer_generator_output_parser = AnswerGeneratorOutputParser()
