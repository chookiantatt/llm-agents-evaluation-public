import datetime
import itertools
import os
from copy import deepcopy

import requests
from dotenv import load_dotenv
from opensearchpy import OpenSearch
from pyspark.sql import SparkSession
from pyspark.sql.functions import udf
from pyspark.sql.types import ArrayType, StringType

load_dotenv()

# Fetch credentials from env
ACCESS_KEY = os.environ.get("ACCESS_KEY")
SECRET_KEY = os.environ.get("SECRET_KEY")
OPENSEARCH_USER = os.environ.get("OPENSEARCH_USER")
OPENSEARCH_PASSWORD = os.environ.get("OPENSEARCH_PASSWORD")
POSTGRES_USER = os.environ.get("POSTGRES_USER")
POSTGRES_PASSWORD = os.environ.get("POSTGRES_PASSWORD")
SNOW_USERNAME = os.environ.get("SNOW_USERNAME")
SNOW_PASSWORD = os.environ.get("SNOW_PASSWORD")
OAUTH_URL = os.environ.get("IAS_HOST", "your-ias-host.example.com")
IAS_CLIENT_ID = os.environ.get("IAS_CLIENT_ID", "<YOUR_IAS_CLIENT_ID>")
IAS_USERNAME = os.environ.get("IAS_USERNAME")
IAS_PASSWORD = os.environ.get("IAS_PASSWORD")


####################
### Case Helpers ###
####################
def get_spark():
    spark = (
        SparkSession.builder.appName("read_delta")
        .config(
            "spark.hadoop.fs.s3a.endpoint",
            "http://your-s3-proxy-host.cluster.local",
        )
        .config(
            "spark.hadoop.fs.s3a.aws.credentials.provider",
            "org.apache.hadoop.fs.s3a.SimpleAWSCredentialsProvider",
        )
        .config("spark.hadoop.fs.s3a.endpoint.region", "eu-de-2")
        .config("spark.hadoop.fs.s3a.access.key", ACCESS_KEY)
        .config("spark.hadoop.fs.s3a.secret.key", SECRET_KEY)
        .config("spark.hadoop.fs.s3a.impl", "org.apache.hadoop.fs.s3a.S3AFileSystem")
        .config(
            "spark.executor.extraJavaOptions",
            "-Dcom.amazonaws.sdk.disableCertChecking=true",
        )
        .config(
            "spark.driver.extraJavaOptions",
            "-Dcom.amazonaws.sdk.disableCertChecking=true",
        )
        .config(
            "spark.executor.extraJavaOptions",
            "-Dcom.amazonaws.services.s3.enableV4=true",
        )
        .config(
            "spark.driver.extraJavaOptions", "-Dcom.amazonaws.services.s3.enableV4=true"
        )
        .config("spark.hadoop.fs.s3a.path.style.access", "true")
        .config("spark.driver.memory", "12g")
        .config("spark.driver.maxResultSize", "8g")
        .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
        .config(
            "spark.sql.catalog.spark_catalog",
            "org.apache.spark.sql.delta.catalog.DeltaCatalog",
        )
        .getOrCreate()
    )
    return spark


def get_es():
    es = OpenSearch(
        [
            "https://"
            + OPENSEARCH_USER
            + ":"
            + OPENSEARCH_PASSWORD
            + "@your-opensearch-host.example.com:443"
        ],
        use_ssl=False,
        verify_certs=False,
        ssl_show_warn=False,
    )
    return es


def get_snow_cases(spark, case_field_str, start_timestamp, end_timestamp):
    endpoint = "s3a://your-snow-bucket/dataset"
    sql_query = """
    SELECT {case_field_str}
    FROM
        (SELECT {1}, ROW_NUMBER() OVER (PARTITION BY correlation_id_display_value ORDER BY closed_at_display_value DESC, sys_updated_on_display_value DESC) as rn
         FROM delta.`{endpoint}`
         WHERE closed_at_display_value>='{start_timestamp}' AND closed_at_display_value<'{end_timestamp}'
         -- AND u_app_component_display_value LIKE 'FI%'
         -- AND u_app_component_display_value NOT LIKE 'FIN%'
        ) tmp
    WHERE rn=1
    """
    df = spark.sql(
        sql_query,
        endpoint=endpoint,
        case_field_str=case_field_str,
        start_timestamp=start_timestamp,
        end_timestamp=end_timestamp,
    )
    return df


def get_initial_component(spark, sys_id):
    audit_endpoint = "s3a://your-csi-bucket/snow_case_audit_push"
    component_master_endpoint = (
        "s3a://your-csi-bucket/snow_sap_component_push"
    )

    sql_query = """
    SELECT documentkey AS sys_id_display_value, ini_component
    FROM(
        SELECT a.fieldname, a.newvalue, a.oldvalue, a.documentkey, a.sys_created_on, b.u_name AS ini_component,
        ROW_NUMBER() OVER (PARTITION BY a.documentkey, a.fieldname ORDER BY a.sys_created_on ASC) as rn
        FROM
            (SELECT * FROM delta.`{audit_endpoint}`
             WHERE documentkey IN {sys_id}
             AND fieldname LIKE '%component%') AS a
        LEFT JOIN delta.`{component_master_endpoint}` AS b
        ON a.oldvalue = b.sys_id
        ) AS c
    WHERE rn=1
    GROUP BY documentkey, ini_component
    """
    init_components = spark.sql(
        sql_query,
        audit_endpoint=audit_endpoint,
        component_master_endpoint=component_master_endpoint,
        sys_id=sys_id,
    )  # .collect()
    return init_components


def find_attached_soln_opensearch(correlation_ids_str, es):
    query = {
        "_source": ["_id", "snow_id", "solns", "solns_kb", "status", "updated_at_dt"],
        "query": {"terms": {"infodoc_id.keyword": correlation_ids_str}},
        "size": 10000,
    }
    search_context = es.search(
        index="ism_cases", body=query, scroll="1m", request_timeout=300
    )
    old_docs = search_context["hits"]["hits"]

    while True:
        scroll_docs = es.scroll(scroll_id=search_context["_scroll_id"], scroll="1m")

        if len(scroll_docs["hits"]["hits"]) == 0:
            break
        old_docs.extend(scroll_docs["hits"]["hits"])

    soln_dict = dict()
    for i in old_docs:
        soln_dict[i["_id"]] = {
            "solns": i["_source"].get("solns", []),
            "solns_kb": i["_source"].get("solns_kb", []),
        }

    return soln_dict


###################
### ISM Helpers ###
###################
def query_ism(
    title,
    description,
    component,
    css_object_id,
    extra_soln_fields=[],
    ranking_mode="semantic",
    clean_text=True,
    top_k=10,
):
    ism_endpoint = "http://your-ism-core-host.cluster.local"

    query = {
        "incident_title": title,
        "problem_description": description,
        "incident_component": component,
        "infodocs2skip": [css_object_id],
        "ranking_mode": ranking_mode,
        "extra_soln_fields": extra_soln_fields,
        "clean_text": clean_text,
        "top_k": top_k,
    }

    resp = requests.post(ism_endpoint, json=query, timeout=60)
    resp = resp.json()

    return resp


def format_ism_recommendations_as_text(ism_response, limit=10):
    """
    Return ISM retrievals as concatenated context

    Parameters:
    - ism_response: json
        ISM API payload
    - limit: int
        number of ISM retrieved docs to use (assume already sorted by Score)

    Returns:
    - recommendations: str
        Formatted recommendations
    """
    recommendations = []
    for i, rec in enumerate(ism_response["results"][:limit]):
        if "resolution" in rec["additional_fields"].keys():
            rec_text = f"Doc {i+1}: \nTitle: {rec['title']} \nSummary: {rec['summary']} \nResolution: {rec['additional_fields']['resolution']}\n"
            recommendations.append(rec_text)
        else:
            rec_text = f"Doc {i+1}: \nTitle: {rec['title']} \nSummary: {rec['summary']} \nResolution: ''\n"
            recommendations.append(rec_text)

    recommendations = "\n".join(recommendations)
    return recommendations


# NOTE: Getting some solutions without resolution field, did not face this issue for all other experiments so far
def format_ism_recommendations_as_json(ism_response, limit=10):
    """
    Format ISM Recommendations for Context Grader, list of dicts where each dict has keys title, summary, resolution
    """
    recommendations = []
    for rec in ism_response["results"][:limit]:
        if "resolution" in rec["additional_fields"].keys():
            doc = {
                "title": rec["title"],
                "summary": rec["summary"],
                "resolution": rec["additional_fields"]["resolution"],
            }
            recommendations.append(doc)
        else:
            doc = {"title": rec["title"], "summary": rec["summary"], "resolution": ""}
            recommendations.append(doc)
    return recommendations


########################
### Solution Helpers ###
########################
def extract_solution_info(es, solution_ids, fields):
    query = {
        "_source": fields,
        "sort": {"last_pipeline_run_dt": "desc"},
        "query": {
            "bool": {
                "filter": {
                    "terms": {
                        "solution_id": solution_ids,
                    }
                }
            }
        },
        "size": 10000,
    }

    search_context = es.search(
        index="ism_solutions", body=query, scroll="1m", request_timeout=300
    )
    old_docs = search_context["hits"]["hits"]

    while True:
        scroll_docs = es.scroll(scroll_id=search_context["_scroll_id"], scroll="1m")

        if len(scroll_docs["hits"]["hits"]) == 0:
            break
        old_docs.extend(scroll_docs["hits"]["hits"])

    results = dict()
    for i in old_docs:
        results[i["_id"]] = i["_source"]
    return results


def check_solution_category(external_comms, soln):

    soln_category = ""

    if external_comms:
        for index, comm in enumerate(external_comms):
            if soln in comm and index == 0:
                # index 0 because logs are arranged from latest to earliest
                soln_category = "solving"
                break
            if soln in comm and index > 0:
                soln_category = "prerequisite"
                break
            else:
                soln_category = "not_mention"
    return soln_category


def extract_external_comms(raw_comms):
    external_comms = list()
    for comm in raw_comms:
        if comm["user"] == "<person> (<sap-id>)" and comm["type"] == "External Info":
            external_comms.append(comm["text"])
    return external_comms


extract_external_comms_udf = udf(extract_external_comms, ArrayType(StringType()))


def extract_first_two_level_component(component):
    component_pieces = component.split("-")
    first_two_levels_component = (
        component_pieces[0] + "-" + component_pieces[1]
        if len(component_pieces) > 1
        else component_pieces[0]
    )
    return first_two_levels_component


extract_first_two_level_component_udf = udf(
    extract_first_two_level_component, StringType()
)


# derive attached solutions from m2m
def clean_solns(soln_list):
    if not soln_list:
        return []
    processed_list = list()
    for soln in soln_list:
        if not soln.isdigit():
            continue
        if soln.startswith("0"):
            soln = str(int(soln))
        if len(soln) > 7:
            continue
        processed_list.append(soln)
    if not processed_list:
        return []
    return processed_list


def label_valid_attached_solutions(
    case_list, attached_solutions_field, es, batch_size=50000
):
    """
    Returns an updated case list with fields for nonspam solutions, and valid solutions suitable for computing benchmarking metrics

    Parameters:
    - case_list: list
        list of cases in json format
    - attached_solutions_field: str
        label of case json field with list of attached solutions
    - es: opensearchpy.client.OpenSearch
        opensearch client instance

    Returns:
    - case_list_cp: list
        updated case list
    """
    if not isinstance(case_list, list) or not isinstance(case_list[0], dict):
        raise TypeError("case_list needs to be list of dictionaries")

    if attached_solutions_field not in case_list[0].keys():
        raise KeyError(f"{attached_solutions_field} not in case json")

    case_list_cp = deepcopy(case_list)

    attached_solution_ids = list(
        set(
            list(
                itertools.chain(
                    *[case[attached_solutions_field] for case in case_list_cp]
                )
            )
        )
    )
    num_batch = len(attached_solution_ids) // batch_size + 1

    solution_info = dict()
    for i in range(num_batch):
        start = i * batch_size
        end = min(start + batch_size, len(case_list))
        print("start:", start, "end:", end, flush=True)

        fields = ["_id", "spam", "released_on_dt", "created_on_dt", "component_range"]
        temp_dict = extract_solution_info(
            es=es, solution_ids=attached_solution_ids[start:end], fields=fields
        )

        solution_info.update(temp_dict)

    component_range_dict = dict()
    for solution in solution_info:
        component_range_dict[solution] = len(
            {
                "-".join(j.split("-")[:2])
                for j in solution_info[solution].get("component_range", {})
            }
        )

    for case in case_list_cp:
        nonspam_solutions = list()
        create_before_solutions = list()
        solving_solutions = list()
        prerequisite_solutions = list()

        ind_attached_solutions = 0
        ind_nonspam_solutions = 0
        ind_create_before_solutions = 0
        ind_solving_solutions = 0
        ind_prerequisite_solutions = 0

        if case["attached_solns_m2m"]:
            ind_attached_solutions = 1
            for solution in case["attached_solns_m2m"]:
                # check one: spam or not
                if not (
                    solution_info.get(solution, {}).get("spam", False)
                    and component_range_dict.get(solution, 0) <= 4
                ):
                    ind_nonspam_solutions = 1
                    nonspam_solutions.append(solution)

                    # check two: solution is created before the case creation or not
                    created_on_dt = solution_info.get(solution, {}).get(
                        "created_on_dt", "1000-10-10T00:00:00"
                    )
                    created_datetime = datetime.datetime.strptime(
                        created_on_dt, "%Y-%m-%dT%H:%M:%S"
                    )
                    if created_datetime < case["sys_created_on_display_value"]:
                        ind_create_before_solutions = 1
                        create_before_solutions.append(solution)

                        # check three: location of attached solutions in the communication logs
                        solution_category = check_solution_category(
                            case["external_comms"], solution
                        )
                        if solution_category == "solving":
                            solving_solutions.append(solution)
                            ind_solving_solutions = 1
                        if solution_category == "prerequisite":
                            prerequisite_solutions.append(solution)
                            ind_prerequisite_solutions = 1

        case["nonspam_solutions"] = nonspam_solutions
        case["valid_solutions"] = create_before_solutions
        case["solving_solutions"] = solving_solutions
        case["prerequisite_solutions"] = prerequisite_solutions

        case["ind_attached_solutions"] = ind_attached_solutions
        case["ind_nonspam_solutions"] = ind_nonspam_solutions
        case["ind_valid_solutions"] = ind_create_before_solutions
        case["ind_solving_solutions"] = ind_solving_solutions
        case["ind_prerequisite_solutions"] = ind_prerequisite_solutions

    return case_list_cp


###########################
### In-House LLM Access ###
###########################
# oauth_client = OAuth2Client(IAS_CLIENT_ID)

# token = oauth_client.fetch_token(
#     url=OAUTH_URL,
#     username=IAS_USERNAME,
#     password=IAS_PASSWORD,
#     grant_type="password")

# def overwrite_authorization(request):
#     oauth_client.ensure_active_token()
#     request.headers["Authorization"] = request.headers["Authorization"].replace(DUMMY_API_KEY, oauth_client.token.get('access_token'))

# async def async_overwrite_authorization(request):
#     oauth_client.ensure_active_token()
#     request.headers["Authorization"] = request.headers["Authorization"].replace(DUMMY_API_KEY, oauth_client.token.get("access_token"))

# PROVIDED_MODELS = {
#     'Llama-3.1-70B-Instruct': {'model': 'meta-llama/Llama-3.1-70B-Instruct', 'llm_service_plan': 'inHouse-Llama-3.1-70B-Instruct'},
#     'Llama-3.1-8B-Instruct': {'model': 'meta-llama/Llama-3.1-8B-Instruct', 'llm_service_plan': 'inHouse-Llama-3.1-8B-Instruct'},
#     'Mistral-7B-Instruct-v0.3': {'model': 'mistralai/Mistral-7B-Instruct-v0.3', 'llm_service_plan': 'inHouse-Mistral-7B-Instruct-v0.3'},
#     'Mixtral-8x7B-Instruct-v0.1': {'model': 'mistralai/Mixtral-8x7B-Instruct-v0.1', 'llm_service_plan': 'inHouse-Mixtral-8x7B-Instruct-v0.1'},
#     'gpt-4o': {'model': 'gpt-4o', 'llm_service_plan': 'BTP-gpt-4o'},
#     'gpt-4o-mini': {'model': 'gpt-4o-mini', 'llm_service_plan': 'BTP-gpt-4o-mini'},
# }

# def get_model(llm):
#     assert llm in PROVIDED_MODELS.keys(), f"Must be one of {PROVIDED_MODELS.keys()}"
#     return PROVIDED_MODELS[llm]['model']

# def get_model_service_plan(llm):
#     assert llm in PROVIDED_MODELS.keys(), f"Must be one of {PROVIDED_MODELS.keys()}"
#     return PROVIDED_MODELS[llm]['llm_service_plan']


# def retry_with_exponential_backoff(func, initial_delay: float = 1, exponential_base: float = 2, jitter: bool = True, max_retries: int = 10):
#     def wrapper(*args, **kwargs):
#         num_retries = 0
#         delay = initial_delay

#         # loop until successful response or max_retries is hit
#         while True:
#             try:
#                 return func(*args, **kwargs)
#             except (RateLimitError, InternalServerError) as e:
#                 num_retries += 1
#                 if num_retries > max_retries:
#                     raise Exception(f"Maximum number of retries ({max_retries}) exceeded.")

#                 # Increment the delay
#                 delay *= exponential_base * (1 + jitter * random.random())
#                 time.sleep(delay)
#                 print(f"Retrying after {delay} seconds")

#     return wrapper

# @retry_with_exponential_backoff
# def invoke_with_backoff(runnable, message):
#     return runnable.invoke(message)

# @retry_with_exponential_backoff
# def ainvoke_with_backoff(runnable, message):
#     return runnable.ainvoke(message)
