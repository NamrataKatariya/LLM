import re, json
import ollama
from langchain.prompts import PromptTemplate
from langchain_ollama import OllamaLLM

# -------------------- Prompt Templates --------------------
column_description_template = """
You are given:
- A database column name
- The description of the table to which this column belongs.

Your task:
- Generate a concise, meaningful description of ONLY the given column, based on its name and the table description.
- Do NOT describe the entire table.
- Return ONLY valid JSON.
- Do not include any explanation, commentary, or text outside of the JSON.

Example output:
{{
    "column_name": "order_id",
    "column_description": "Unique identifier for each customer order."
}}

Input:
column_name: {column_name}
table_description: {table_definition}
"""

table_description_template = """
Input:
Table Name: {table_name}

Your task:
- Return a concise, high-level description of the entire table (NOT column-level).
- The description should summarize the purpose of the table in 1–2 sentences.
- Return ONLY valid JSON.
- Do not include any explanation, commentary, or text outside of the JSON.

Example output (follow this format, but describe the given table name instead):
{{
  "table_name": "{table_name}",
  "table_description": "<concise description here>"
}}
"""

# -------------------- Helpers --------------------
def extract_json(text: str):
    """Extract first JSON object from model output"""
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            return None
    return None

# -------------------- Generators --------------------
def generate_table_descriptions(table_name: str) -> dict:
    formatted_prompt = table_description_template.format(table_name=table_name)

    try:
        response = ollama.chat(
            model="tinydolphin:1.1b",
            messages=[{"role": "user", "content": formatted_prompt}]
        )
        raw_content = response.get("message", {}).get("content", "")
        parsed = extract_json(raw_content)

        if parsed and parsed.get("table_description") not in ("", None, "<concise description here>"):
            return parsed
        # fallback description
        return {
            "table_name": table_name,
            "table_description": f"Table {table_name} stores data related to {table_name.replace('_',' ')}."
        }

    except Exception as e:
        print(f"Description Error: {e}")
        return {"table_name": table_name, "table_description": "Description not available"}


def generate_column_descriptions(column_name, table_definition) -> dict:
    formatted_prompt = column_description_template.format(
        column_name=column_name,
        table_definition=table_definition
    )

    try:
        response = ollama.chat(
            model="tinydolphin:1.1b",
            messages=[{"role": "user", "content": formatted_prompt}]
        )
        raw_content = response["message"]["content"]
        parsed = extract_json(raw_content)

        if parsed and parsed.get("column_description") not in ("", None):
            return parsed
        # fallback
        return {
            "column_name": column_name,
            "column_description": f"Column {column_name} in {table_definition}"
        }

    except Exception as e:
        print(f"Column Description Error: {e}")
        return {"column_name": column_name, "column_description": "Description not available"}

# -------------------- Add Missing Descriptions --------------------
def add_missing_description(obj, table_definition=None, type="column"):
    if type == "column":
        if not obj.get("column_description") or len(obj.get("column_description").strip()) == 0:
            obj.update(generate_column_descriptions(obj["column_name"], table_definition))
        return obj
    else:
        if not obj.get("table_description") or len(obj.get("table_description").strip()) == 0:
            obj.update(generate_table_descriptions(obj["table_name"]))
        return obj

# -------------------- Processors --------------------
def get_description(table_set):
    processed_data_result = []
    print(' get description called')
    for table in table_set:
        print('table value - ', table)
        updated_table = add_missing_description(table, type="table")
        print('table desc - ', updated_table["table_description"])

        columns = [
            add_missing_description(column, updated_table["table_description"], type="column")
            for column in table["columns"]
        ]

        processed_data_result.append({
            "table_name": updated_table["table_name"],
            "table_description": updated_table["table_description"],
            "columns": columns,
        })

    return processed_data_result


def process_data(data):
    source_tables, target_tables = data["source_tables"], data["target_tables"]

    processed_data = {
        "source_tables": get_description(source_tables),
        "target_tables": get_description(target_tables),
    }

    expanded_columns = {"expanded_columns": [processed_data]}
    return expanded_columns

####################
def llm_retrieve(query, candidates, k=3, model="tinydolphin:1.1b"):
    prompt = f"""
You are given a query about a source column and a list of candidate target columns.
Select the {k} most relevant target columns.

Query:
{query}

Candidates:
{chr(10).join(candidates)}

Return ONLY a JSON array of the top {k} candidate column strings from the list above.
Do not add explanations or extra text.
"""
    response = ollama.chat(
        model=model,
        messages=[{"role": "user", "content": prompt}]
    )
    raw_output = response["message"]["content"].strip()

    try:
        matches = json.loads(raw_output)
        if isinstance(matches, list):
            return matches[:k]
    except Exception:
        # fallback: just return first k candidates if LLM parsing fails
        return candidates[:k]

    return candidates[:k]


class LLMRetriever:
    """Mimics LangChain retriever but powered by Ollama."""
    def __init__(self, candidates, model="tinydolphin:1.1b"):
        self.candidates = candidates
        self.model = model

    def get_relevant_documents(self, query, k=3):
        matches = llm_retrieve(query, self.candidates, k=k, model=self.model)
        # mimic retriever Document objects with .page_content
        return [{"page_content": m} for m in matches]


# -----------------------------
# Main Processing Function
# -----------------------------
def process_expanded_columns(data):
    expanded_columns = data.get("expanded_columns", [])

    if not expanded_columns:
        return []

    output_mappings = []
    target_columns = []
    target_lookup = {}

    # Collect all target columns
    for entry in expanded_columns:
        for table in entry.get("target_tables", []):
            table_name = table.get("table_name", "Unknown Target Table")
            for col in table.get("columns", []):
                col_description = col.get("column_description", "No description available").strip() or "No description available"
                col_datatype = col.get("data_type", "Unknown Data Type")

                column_text = f"{col['column_name']} ({col_datatype}) - {col_description}"
                target_columns.append(column_text)
                target_lookup[column_text] = {
                    "table_name": table_name,
                    "data_type": col_datatype
                }

    # Build LLM retriever
    retriever = LLMRetriever(target_columns)

    # Process source tables
    for entry in expanded_columns:
        for table in entry.get("source_tables", []):
            source_table_name = table.get("table_name", "Unknown Source Table")
            for col in table.get("columns", []):
                source_column_name = col["column_name"]
                source_datatype = col.get("data_type", "Unknown Data Type")
                source_column_description = col.get("column_description", "No description available").strip() or "No description available"

                query = f"{source_column_name} ({source_datatype}) - {source_column_description}"
                best_matches = retriever.get_relevant_documents(query, k=3)

                target_mappings = []
                for best_match in best_matches:
                    match_text = best_match["page_content"]
                    target_intro = target_lookup.get(match_text, {})
                    target_table_name = target_intro.get("table_name", "unknown")

                    # Split "col (datatype) - description"
                    if " - " in match_text:
                        target_column_full, target_column_description = match_text.split(" - ", maxsplit=1)
                        if " (" in target_column_full:
                            target_column_name, target_data_type = target_column_full.rsplit(" (", maxsplit=1)
                            target_data_type = target_data_type.rstrip(")")
                        else:
                            target_column_name = target_column_full
                            target_data_type = "Unknown"
                    else:
                        target_column_name = match_text
                        target_data_type = "Unknown"
                        target_column_description = "No description available"

                    target_mappings.append({
                        "table_name": target_table_name,
                        "column_name": target_column_name,
                        "column_datatype": target_data_type,
                        "description": target_column_description
                    })

                output_mappings.append({
                    "type": "source",
                    "table_name": source_table_name,
                    "column_name": source_column_name,
                    "column_datatype": source_datatype,
                    "description": source_column_description,
                    "targets": target_mappings
                })

    return output_mappings
############ ---------------- LLM Init -------------
llama_llm = OllamaLLM(model="tinydolphin:1.1b")
#################
# ---------------- Rerank ----------------
def rerank_documents(state):
    relevant_expanded_queries = state["relevant_expanded_queries"]
    top_n = 3

    reranker_prompt = PromptTemplate(
        input_variables=["record", "doc"],
        template="Rate similarity (0-100) between source column: {record} and target column: {doc}. "
                 "Only return a number."
    )
    reranker_chain = reranker_prompt | llama_llm

    reranked_list = [reranker_sync(reranker_chain, record, top_n) for record in relevant_expanded_queries]
    reranked_list = [r for r in reranked_list if r]

    return {"ranked_records": reranked_list}

# ---------------- Sync ----------------
def reranker_sync(reranker_chain, record, top_n=1):
    record_copy = record.copy()
    record_copy.pop("targets", None)

    if not record.get("targets"):
        return None

    scored_records = [rating_doc(reranker_chain, record_copy, doc) for doc in record["targets"]]
    reranked_records = sorted(scored_records, key=lambda x: x[1], reverse=True)

    # Build match structure
    matches = []
    for doc, score in reranked_records[:top_n]:
        matches.append({
            "target_table": doc.get("table_name", ""),
            "target_column": doc.get("column_name", ""),
            "confidence_score": score
        })

    return {
        "source_table": record.get("table_name", ""),
        "source_column": record.get("column_name", ""),
        "matches": matches
    }


# ---------------- Rating ----------------
def rating_doc(reranker_chain, record_copy, doc):
    """
    Rates similarity between source column and target column.
    Uses heuristics first, falls back to LLM if needed.
    """
    source_col = (record_copy.get("column_name") or "").strip().lower()
    target_col = (doc.get("column_name") or "").strip().lower()
    source_dtype = (record_copy.get("data_type") or "").strip().lower()
    target_dtype = (doc.get("data_type") or "").strip().lower()

    # ---- Heuristic Fast-Path (no LLM needed) ----
    if source_col == target_col and source_dtype == target_dtype:
        return (doc, 100.0)
    if source_col == target_col:
        return (doc, 80.0)
    if source_dtype == target_dtype:
        return (doc, 60.0)
    if (source_dtype, target_dtype) in [
        ("int", "bigint"), ("varchar", "text"), ("float", "double"),
        ("char", "varchar"), ("datetime", "string"), ("varchar", "string")
    ]:
        return (doc, 50.0)

    # ---- LLM Fallback (ask only for a number) ----
    input_data = {"record": source_col, "doc": target_col}
    response = reranker_chain.invoke(input_data, temperature=0)

    # Extract number safely
    match = re.search(r"\d+", str(response.content))
    score = float(match.group()) if match else 0.0

    return (doc, min(score, 100.0))



####################

# -------------------- Main --------------------
if __name__ == "__main__":
    with open("C:\\Users\\ADMIN\\PyCharmMiscProject\\.venv\\new_tables.json", "r") as f:
        data = json.load(f)

    processed_data = process_data(data)
    print(json.dumps(processed_data, indent=4))
    relevant_expanded_queries = process_expanded_columns(processed_data)

    # if you want to see it as JSON
    print(json.dumps(relevant_expanded_queries, indent=4))
    # Creating state dictionary
    state = {"relevant_expanded_queries": relevant_expanded_queries}

    # Running reranker
    reranked_output = rerank_documents(state)
    print(json.dumps(reranked_output, indent=4))