import os

from crewai import Agent, Crew, Process, Task
from crewai.project import CrewBase, after_kickoff, agent, before_kickoff, crew, task
from dotenv import load_dotenv
from output_guardrails import context_grader_output_guardrail

from language_models import gpt_4o

load_dotenv()

CERTIFICATE = (
    "/etc/ssdl-ca-certs/tls.crt"
    if os.path.isfile("/etc/ssdl-ca-certs/tls.crt")
    else False
)


@CrewBase
class ContextGraderCrew:
    """
    Context Grader Crew.
    Currently, only a single context_grader LLM with a single task, grade_context.
    """

    agents_config = "config/context_grader/agents.yaml"
    tasks_config = "config/context_grader/tasks.yaml"
    llm = gpt_4o

    @before_kickoff
    def log_context_grader_before(self, inputs):
        return inputs

    @after_kickoff
    def log_context_grader_after(self, output):
        return output

    @agent
    def context_grader(self) -> Agent:
        cg_agent = Agent(
            config=self.agents_config["context_grader"],
            llm=self.llm,
            tools=[],
            function_calling_llm=None,
            max_iter=3,
            max_rpm=10,
            memory=False,
            verbose=False,
            allow_delegation=False,
            step_callback=None,
            cache=False,
            system_template="",
            prompt_template="",
            response_template="",
            allow_code_execution=False,
            max_retry_limit=2,
            respect_context_window=True,
            knowledge_sources=[],
            use_system_prompt=True,
        )

        return cg_agent

    @task
    def grade_context(self) -> Task:
        cg_task = Task(
            config=self.tasks_config["grade_context"],
            tools=[],
            context=[],
            async_execution=False,
            human_input=False,
            output_file="",
            guardrail=context_grader_output_guardrail,
        )

        return cg_task

    @crew
    def context_grader_crew(self) -> Crew:
        cg_crew = Crew(
            agents=self.agents,  # Automatically created by @agent decorator
            tasks=self.tasks,  # Automatically created by @task decorator
            process=Process.sequential,
            verbose=True,
            manager_llm=None,
            function_calling_llm=None,
            config={},
            max_rpm=None,
            memory=False,
            memory_config={},
            cache=False,
            step_callback=None,
            task_callback=None,
            share_crew=False,
            output_log_file=None,
            manager_agent=None,
            prompt_file=None,
            planning=None,
            planning_llm=None,
        )

        return cg_crew
