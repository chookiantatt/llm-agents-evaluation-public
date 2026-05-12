import os

import httpx
import litellm
from authlib.integrations.httpx_client import OAuth2Client
from crewai import LLM, Agent, Crew, Process, Task
from crewai.project import CrewBase, agent, crew, task

CERTIFICATE = (
    "/etc/ssdl-ca-certs/tls.crt"
    if os.path.isfile("/etc/ssdl-ca-certs/tls.crt")
    else False
)

# If you want to run a snippet of code before or after the crew starts,
# you can use the @before_kickoff and @after_kickoff decorators
# https://docs.crewai.com/concepts/crews#example-crew-class-with-decorators


@CrewBase
class Mycrew:
    """Mycrew crew"""

    # Learn more about YAML configuration files here:
    # Agents: https://docs.crewai.com/concepts/agents#yaml-configuration-recommended
    # Tasks: https://docs.crewai.com/concepts/tasks#yaml-configuration-recommended
    agents_config = "config/agents.yaml"
    tasks_config = "config/tasks.yaml"

    OAUTH_URL = os.environ.get("OAUTH_URL")
    IAS_CLIENT_ID = os.environ.get("IAS_CLIENT_ID")
    IAS_USERNAME = os.environ.get("IAS_USERNAME")
    IAS_PASSWORD = os.environ.get("IAS_PASSWORD")

    oauth_client = OAuth2Client(IAS_CLIENT_ID)

    token = oauth_client.fetch_token(
        url=OAUTH_URL,
        username=IAS_USERNAME,
        password=IAS_PASSWORD,
        grant_type="password",
    )

    litellm.client_session = httpx.Client(verify=CERTIFICATE)

    llm = LLM(
        model="hosted_vllm/gpt-4o-mini",
        api_base="https://your-llm-proxy-host.example.com/v1",
        temperature=0,
        max_tokens=1024,
        headers={
            "Authorization": f"Bearer {oauth_client.token['access_token']}",
            "Content-Type": "application/json",
            "Accept": "application/json",
            "LLM-Service-Plan": "BTP-gpt-4o-mini",
        },
    )

    # If you would like to add tools to your agents, you can learn more about it here:
    # https://docs.crewai.com/concepts/agents#agent-tools
    @agent
    def researcher(self) -> Agent:
        return Agent(
            config=self.agents_config["researcher"], verbose=True, llm=self.llm
        )

    @agent
    def reporting_analyst(self) -> Agent:
        return Agent(
            config=self.agents_config["reporting_analyst"], verbose=True, llm=self.llm
        )

    # To learn more about structured task outputs,
    # task dependencies, and task callbacks, check out the documentation:
    # https://docs.crewai.com/concepts/tasks#overview-of-a-task
    @task
    def research_task(self) -> Task:
        return Task(
            config=self.tasks_config["research_task"],
        )

    @task
    def reporting_task(self) -> Task:
        return Task(config=self.tasks_config["reporting_task"], output_file="report.md")

    @crew
    def crew(self) -> Crew:
        """Creates the Mycrew crew"""
        # To learn how to add knowledge sources to your crew, check out the documentation:
        # https://docs.crewai.com/concepts/knowledge#what-is-knowledge

        return Crew(
            agents=self.agents,  # Automatically created by the @agent decorator
            tasks=self.tasks,  # Automatically created by the @task decorator
            process=Process.sequential,
            verbose=True,
            # process=Process.hierarchical, # In case you wanna use that instead https://docs.crewai.com/how-to/Hierarchical/
        )
