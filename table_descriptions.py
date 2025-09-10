import re,json
import ollama
column_description_template = """
You are given:
- A database column name
- The description of the table to which this column belongs.

Your task:
- Generate a concise, meaningful description of ONLY the given column, based on its name and the table description.
- Do NOT describe the entire table.
- Return ONLY in JSON format.

Example output:
{{
    "column_name": "order_id",
    "column_description": "Unique identifier for each customer order."
}}

Input:
column_name: {column_name}
table_description: {table_definition}
"""

table_description_template =  """
    You are given a  table name.
    
    Input:
    Table Name: {table_name}

    Your task:
    - Return a concise, high-level description of the entire table (NOT column-level).
    - The description should summarize the purpose of the table in 1–2 sentences.
    - Return ONLY in JSON format.
    - Do not include any explanation, commentary, or text outside of the JSON.
    - If you add anything else, the output will be rejected.

    Example output (follow this format, but describe the given table name instead):
    {{

    
      "table_name": "<table_name>",
      "table_description": "<concise description here>"

    }}
    """

def generate_table_descriptions(table_name: str) -> str:
    # format prompt template with table name
    prompt_template = table_description_template
    input_variables = {'table_name': table_name}
    formatted_prompt = prompt_template.format(**input_variables)

    try:
        # Call Ollama tinydolphin:1.1b
        response = ollama.chat(
            model="tinydolphin:1.1b",
            messages=[{"role": "user", "content": formatted_prompt}]
        )

        # Safely extract assistant response only
        raw_content = response.get("message", {}).get("content", "")

        # Remove any special tags, JSON fences, or markdown fences
        cleaned_response = re.sub(r"<\|.*?\|>", "", raw_content)  # remove <|...|> tags
        cleaned_response = re.sub(r"```(?:json)?\n?", "", cleaned_response)  # remove ```json
        cleaned_response = re.sub(r"```", "", cleaned_response)  # remove closing ```
        cleaned_response = cleaned_response.strip()

        return cleaned_response

    except Exception as e:
        print(f"Description Error: {e}")
        return "Description not available (API Error)"

########################
def generate_column_descriptions(column_name, table_definition):
    # format prompt template with column name and table definition
    prompt_template = column_description_template
    input_variables = {
        'column_name': column_name,
        'table_definition': table_definition
    }
    formatted_prompt = prompt_template.format(**input_variables)

    try:
        # send request to tinydolphin:1.1b model
        response = ollama.chat(
            model="tinydolphin:1.1b",
            messages=[{"role": "user", "content": formatted_prompt}]
        )

        # get the text response
        output_text = response["message"]["content"]

        # clean up (remove json markers if present)
        cleaned_response = re.sub(pattern=r"```json\n?", repl="", string=output_text).strip()
        return cleaned_response

    except Exception as e:
        print(f"Column Description Error: {e}")
        return "Description not available (Ollama Error)"
######################
def add_missing_description(obj, table_definition=None, type="column"):
    if type == "column":
        if not obj.get("column_description") or len(obj.get("column_description").strip()) == 0:
            obj["column_description"] = generate_column_descriptions(
                obj["column_name"],
                table_definition,
            )
        return obj
    else:
        print("table desc check :",obj.get("table_description"),'-',len(obj.get("table_description").strip()))
        if not obj.get("table_description") or len(obj.get("table_description").strip()) == 0:
            obj["table_description"] = generate_table_descriptions(
                obj["table_name"]
            )
        return obj["table_name"], obj["table_description"]

# Process source and target tables and add description
# Process source and target tables and add description
def get_description(table_set):
    processed_data_result = []
    print(' get description called')
    for table in table_set:
        print('table value - ',table)

        table_name, table_description = add_missing_description(table, type="table")  # Update generated description
        print( 'table desc - ', table_description )
        '''
        columns = [
            add_missing_description(column, table_description, type="column")
            # generate_column_descriptions(column_names, llm)
            for column in table["columns"]
        ]

        processed_data_result.append({
            "table_name": table_name,
            "table_description": table_description,
            "columns": columns,
        })

    return processed_data_result
    '''
###############

def process_data(data):
    # Extract source and target tables
    source_tables, target_tables = data["source_tables"], data["target_tables"]

    #print(source_tables)
    #print(target_tables)


    # Get descriptions for source and target tables
    processed_data = {
        "source_tables": get_description(source_tables),
        "target_tables": get_description(target_tables),
    }

    expanded_columns = {"expanded_columns": [processed_data]}

    # Optional: Save processed data to file
    # with open("processed_tables.json", "w") as f:
    #     json.dump(processed_data, f, indent=4)
    # return print("Success")

    # print("expanded_columns -->", expanded_columns)
    return expanded_columns

# Example usage
if __name__ == "__main__":
    with open("C:\\Users\\ADMIN\\PyCharmMiscProject\\.venv\\new_tables.json", "r") as f:
        data = json.load(f)  # ✅ gives you a dict, not a file handle

    # Call your function
    result = process_data(data)

    # Print result nicely
    print(json.dumps(result, indent=4))

'''
result_table_desc = generate_table_descriptions("Customer_Orders")
# result_table_desc = "This is table for customer orders"
# result = generate_column_descriptions("order_id",result_table_desc)

# print(result_table_desc)
match = re.search(r'\{[^}]*\}', result_table_desc, re.DOTALL)
if match:
    json_str = match.group(0)
    try:
        data = json.loads(json_str)
        table_name = data.get('table_name')
        table_desc = data.get('table_description')
        print('##########')
        print("Table Name:", table_name)
        print("Table Description:", table_desc)
    except json.JSONDecodeError:
        print("Error parsing JSON")
else:
    print("No JSON found")

result_column_desc = generate_column_descriptions("order_id", table_desc)
# print('result_column_desc',result_column_desc)
# remove markdown code fences (```json ... ```)
cleaned = re.sub(r"```(?:json)?", "", result_column_desc)
# remove "Output:" lines that some models add
cleaned = re.sub(r"^Output:\s*", "", cleaned, flags=re.MULTILINE)
# strip whitespace
print('col desc', cleaned)
'''