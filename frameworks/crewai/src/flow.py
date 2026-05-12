import ast
import json

from crewai.flow.flow import Flow, listen, or_, router, start
from crews.answer_generator_crew import AnswerGeneratorCrew
from crews.context_grader_crew import ContextGraderCrew
from crews.query_rewriter_crew import QueryRewriterCrew
from pydantic_types import AgentFlowOutput
from state import AgentState

from tools.auto_response_tool import AutoResponseTool
from tools.incident_solution_matching_tool import IncidentSolutionMatchingTool

# from tools.incident_solution_matching_rag_tool import IncidentSolutionMatchingRAGTool


class AgentFlow(Flow[AgentState]):

    @start()
    def flow_start(self):

        self._log_flow_event("\n\n---AT STEP: flow_start---\n\n")

        query_json = ast.literal_eval(self.state.query)
        self.state.qid = query_json["qid"]
        self.state.case_title = query_json["case_title"]
        self.state.case_description = query_json["case_description"]
        self.state.clean_title = query_json["clean_title"]
        self.state.clean_description = query_json["clean_description"]
        self.state.clean_component = query_json["clean_component"]
        self.state.case_component = query_json["case_component"]
        self.state.case_product = query_json["case_product"]
        self.state.valid_solutions = query_json["valid_solutions"]
        self.state.initial_query = (
            query_json["clean_title"] + query_json["clean_description"]
        )
        self.state.prev_node = "flow_start"

        return self.state

    @router(or_("flow_start", "not_confident", "not_relevant", "not_resolved"))
    def tool_router(self):
        self._log_flow_event("\n\n---AT STEP: tool_router---\n\n")
        self._log_flow_event(f"N TURNS: {self.state.n_turns}")

        if self.state.n_turns == 3:
            self._log_flow_event("\n\n---ROUTER DECISION: ROUTE TO flow_end---\n\n")
            self.state.n_turns += 1
            self.state.prev_node = "tool_router"
            return "max_iterations"

        elif self.state.prev_node == "flow_start" and self.state.n_turns == 0:
            self._log_flow_event(
                "\n\n---ROUTER DECISION: ROUTE TO auto_response---\n\n"
            )
            self.state.n_turns += 1
            self.state.prev_node = "tool_router"
            return "route_to_auto_response"

        elif self.state.n_turns == 1:
            self._log_flow_event(
                "\n\n---ROUTER DECISION: ROUTE TO incident_solution_matching---\n\n"
            )
            self.state.n_turns += 1
            self.state.prev_node = "tool_router"
            return "route_to_incident_solution_matching"

        elif self.state.n_turns >= 2:
            self._log_flow_event(
                "\n\n---ROUTER DECISION: ROUTE TO query_rewriter---\n\n"
            )
            self.state.n_turns += 1
            self.state.prev_node = "tool_router"
            return "route_to_query_rewriter"

    @router("route_to_auto_response")
    def auto_response(self):
        self._log_flow_event("\n\n---AT STEP: auto_response---\n\n")

        self.state.prev_node = "auto_response"

        query = self.state.query
        auto_response_tool = AutoResponseTool()
        documents = auto_response_tool.run(query)

        if len(documents) != 0:
            self._log_flow_event(
                "\n\n---AUTO RESPONSE CONFIDENCE DECISION: HIGH CONFIDENCE, ROUTE TO customer---\n\n"
            )
            return "confident"
        else:
            self._log_flow_event(
                "\n\n---AUTO RESPONSE CONFIDENCE DECISION: LOW CONFIDENCE, ROUTE TO router---\n\n"
            )
            return "not_confident"

    @listen("route_to_query_rewriter")
    def query_rewriter(self):
        self._log_flow_event("\n\n---AT STEP: query_rewriter---\n\n")

        case_title = self.state.clean_title
        case_description = self.state.clean_description
        context = self.state.pseudo_relevance_feedback_top3
        query = self.state.query
        query_json = ast.literal_eval(query)

        msg = {
            "case_title": case_title,
            "case_description": case_description,
            "context": context,
        }

        qr_crew = QueryRewriterCrew().query_rewriter_crew()
        qr_crew_output = qr_crew.kickoff(inputs=msg)

        # Returned output from kickoff is CrewOutput object
        # CrewOutput object has tasks_output field which is a list of TaskOutput objects
        # raw field in TaskOutput object contains the final answer by the crew
        # Since crews in this flow is one agent, with one task, we index from 0th position
        rewritten_query = qr_crew_output.tasks_output[0].raw

        query_json["case_description"] += rewritten_query
        new_query = json.dumps(query_json)

        self.state.query = new_query
        self.state.rewritten_query = rewritten_query
        self.state.prev_node = "query_rewriter"

        return self.state

    @listen(or_("route_to_incident_solution_matching", "query_rewriter"))
    def incident_solution_matching(self):
        self._log_flow_event("\n\n---AT STEP: incident_solution_matching---\n\n")

        query = self.state.query
        ism_tool = IncidentSolutionMatchingTool()
        documents = ism_tool.run(query)

        prf = "\n".join(
            [
                f"Document {i+1}: {doc.page_content}"
                for i, doc in enumerate(documents[:3])
            ]
        )

        self.state.documents = documents
        self.state.pseudo_relevance_feedback_top3 = prf
        self.state.prev_node = "incident_solution_matching"

        return self.state

    @listen("incident_solution_matching")
    def incident_solution_matching_rag(self):
        self._log_flow_event("\n\n---AT STEP: incident_solution_matching_rag---\n\n")

        # TODO: Integrate ISM RAG

        self.state.prev_node = "incident_solution_matching_rag"

        return self.state

    @router("incident_solution_matching_rag")
    def context_grader(self):
        self._log_flow_event("\n\n---AT STEP: context_grader---\n\n")

        self.state.prev_node = "context_grader"

        case_title = self.state.case_title
        case_description = self.state.case_description
        documents = self.state.documents

        documents = [
            {
                "title": doc.page_content.lower().strip().split(":")[1][:-9],
                "summary": doc.page_content.lower().strip().split(":")[2][:-11],
                "resolution": doc.page_content.lower().strip().split(":")[3],
            }
            for doc in documents
        ]

        cg_crew = ContextGraderCrew().context_grader_crew()

        cg_crew_outputs = [
            cg_crew.kickoff(
                inputs={
                    "case_title": case_title,
                    "case_description": case_description,
                    "doc_title": doc["title"],
                    "doc_summary": doc["summary"],
                    "doc_resolution": doc["resolution"],
                }
            )
            for doc in documents
        ]

        # Returned output from kickoff is CrewOutput object
        # CrewOutput object has tasks_output field which is a list of TaskOutput objects
        # raw field in TaskOutput object contains the final answer by the crew
        # Since crews in this flow is one agent, with one task, we index from 0th position
        # Since Context Grader is kickoff for each query-doc pair, need to extract from each CrewOutput
        relevances = [
            crew_output.tasks_output[0].raw for crew_output in cg_crew_outputs
        ]

        if "<yes>" in relevances:
            self._log_flow_event(
                "\n\n---CONTEXT GRADER DECISION: RELEVANT, ROUTE TO answer_generator---\n\n"
            )
            return "relevant"
        else:
            self._log_flow_event(
                "\n\n---CONTEXT GRADER DECISION: NOT RELEVANT, ROUTE TO router---\n\n"
            )
            return "not_relevant"

    @listen("relevant")
    def answer_generator(self):
        self._log_flow_event("\n\n---AT STEP: answer_generator---\n\n")

        case_title = self.state.clean_title
        case_description = self.state.clean_description
        context = self.state.pseudo_relevance_feedback_top3

        msg = {
            "case_title": case_title,
            "case_description": case_description,
            "context": context,
        }

        ag_crew = AnswerGeneratorCrew().answer_generator_crew()
        ag_crew_output = ag_crew.kickoff(inputs=msg)

        # Returned output from kickoff is CrewOutput object
        # CrewOutput object has tasks_output field which is a list of TaskOutput objects
        # raw field in TaskOutput object contains the final answer by the crew
        # Since crews in this flow is one agent, with one task, we index from 0th position
        answer = ag_crew_output.tasks_output[0].raw

        self.state.answer = answer
        self.state.prev_node = "answer_generator"

        return self.state

    @router(or_("answer_generator", "confident"))
    def customer(self):
        self._log_flow_event("\n\n---AT STEP: customer---\n\n")

        self.state.prev_node = "customer"

        customer_feedback = input(
            f"""
            Does the following resolve your case:\n
            Answer: {self.state.answer}\n
            Documents: {self.state.documents}
            """
        )

        if customer_feedback.lower() == "yes":
            self._log_flow_event(
                "\n\n---CUSTOMER DECISION: RESOLVED, ROUTE TO flow_end---\n\n"
            )
            return "resolved"
        else:
            self._log_flow_event(
                "\n\n---CUSTOMER DECISION: NOT RESOLVED, ROUTE TO router---\n\n"
            )
            return "not_resolved"

    @listen(or_("resolved", "max_iterations"))
    def flow_end(self):
        self._log_flow_event("\n\n---AT STEP: flow_end---\n\n")

        agent_flow_output = AgentFlowOutput(
            answer=self.state.answer, documents=self.state.documents
        )

        return agent_flow_output
