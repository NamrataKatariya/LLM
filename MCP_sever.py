import re, json, ollama, logging, sys
from langchain.prompts import PromptTemplate
from langchain_ollama import OllamaLLM

# ✅ MCP imports
from mcp.server.fastmcp import FastMCP

# ---------------- Utility ----------------
def extract_json(text: str):
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            return None
    return None

# ---------------- Agents ----------------
class TableDescriptionAgent:
    def __init__(self, model="tinydolphin:1.1b"):
        self.model = model

    def run(self, table_name: str):
        prompt = f"""
        Table Name: {table_name}
        Task: Return concise JSON description.

        Example:
        {{
            "table_name": "{table_name}",
            "table_description": "Short high-level summary"
        }}
        """
        try:
            resp = ollama.chat(model=self.model, messages=[{"role": "user", "content": prompt}])
            parsed = extract_json(resp.get("message", {}).get("content", ""))
            return parsed or {"table_name": table_name,
                              "table_description": f"Table {table_name} stores data related to {table_name}"}
        except Exception:
            return {"table_name": table_name, "table_description": f"Table {table_name}"}


class ColumnDescriptionAgent:
    def __init__(self, model="tinydolphin:1.1b"):
        self.model = model

    def run(self, column_name, table_description):
        prompt = f"""
        Column: {column_name}
        Table Description: {table_description}
        Task: Return concise JSON column description.
        """
        try:
            resp = ollama.chat(model=self.model, messages=[{"role": "user", "content": prompt}])
            parsed = extract_json(resp.get("message", {}).get("content", ""))
            return parsed or {"column_name": column_name,
                              "column_description": f"{column_name} in {table_description}"}
        except Exception:
            return {"column_name": column_name, "column_description": f"{column_name}"}


class RetrieverAgent:
    def __init__(self, candidates, model="tinydolphin:1.1b"):
        self.candidates = candidates
        self.model = model

    def run(self, query, k=3):
        prompt = f"""
        You are given a source column description and target candidates.

        Query:
        {query}

        Candidates:
        {chr(10).join(self.candidates)}

        Return ONLY a JSON list of the top {k} candidate strings.
        """
        try:
            resp = ollama.chat(model=self.model, messages=[{"role": "user", "content": prompt}])
            parsed = json.loads(resp["message"]["content"])
            if isinstance(parsed, list):
                return parsed[:k]
        except Exception:
            return self.candidates[:k]
        return self.candidates[:k]


class RerankerAgent:
    def __init__(self, model="tinydolphin:1.1b"):
        self.llm = OllamaLLM(model=model)

    def run(self, record, targets, top_n=3):
        scored = [self._score(record, t) for t in targets]
        ranked = sorted(scored, key=lambda x: x[1]["confidence"], reverse=True)
        return ranked[:top_n]

    def _score(self, record, doc):
        source_col = (record.get("column_name") or "").lower()
        target_col = (doc.get("column_name") or "").lower()
        source_dtype = (record.get("column_datatype") or "").lower()
        target_dtype = (doc.get("column_datatype") or "").lower()

        if source_col == target_col and source_dtype == target_dtype:
            return (doc, {"confidence": 100.0, "method": "heuristic (exact col+dtype)"})
        if source_col == target_col:
            return (doc, {"confidence": 80.0, "method": "heuristic (col match)"})
        if source_dtype == target_dtype:
            return (doc, {"confidence": 60.0, "method": "heuristic (dtype match)"})

        prompt = PromptTemplate(
            input_variables=["record", "doc"],
            template="Rate similarity (0-100) between source: {record} and target: {doc}. Only return a number."
        )
        chain = prompt | self.llm
        resp = chain.invoke({"record": source_col, "doc": target_col})
        import re
        m = re.search(r"\d+", str(resp))
        score = float(m.group()) if m else 0.0

        return (doc, {"confidence": min(score, 100.0), "method": "llm"})


class OrchestratorAgent:
    def __init__(self, model="tinydolphin:1.1b"):
        self.table_agent = TableDescriptionAgent(model)
        self.column_agent = ColumnDescriptionAgent(model)
        self.model = model

    def run(self, source_tables, target_tables):
        enriched = {"source_tables": [], "target_tables": []}

        for t in source_tables:
            tdesc = self.table_agent.run(t["table_name"])
            table_desc = tdesc.get("table_description", f"Table {t['table_name']}")
            cols = []
            for c in t["columns"]:
                cdesc = self.column_agent.run(c["column_name"], table_desc)
                cols.append({**c, **cdesc})
            enriched["source_tables"].append({"table_name": tdesc["table_name"], "table_description": table_desc, "columns": cols})

        for t in target_tables:
            tdesc = self.table_agent.run(t["table_name"])
            table_desc = tdesc.get("table_description", f"Table {t['table_name']}")
            cols = []
            for c in t["columns"]:
                cdesc = self.column_agent.run(c["column_name"], table_desc)
                cols.append({**c, **cdesc})
            enriched["target_tables"].append({"table_name": tdesc["table_name"], "table_description": table_desc, "columns": cols})

        candidates, lookup = [], {}
        for t in enriched["target_tables"]:
            for c in t["columns"]:
                text = f"{c['column_name']} ({c.get('data_type','Unknown')}) - {c.get('column_description','')}"
                candidates.append(text)
                lookup[text] = {"table_name": t["table_name"],
                                "column_name": c["column_name"],
                                "column_datatype": c.get("data_type", "Unknown"),
                                "column_description": c.get("column_description", "")}

        retriever = RetrieverAgent(candidates, self.model)
        reranker = RerankerAgent(self.model)

        mappings = []
        for t in enriched["source_tables"]:
            for c in t["columns"]:
                query = f"{c['column_name']} ({c.get('data_type','Unknown')}) - {c.get('column_description','')}"
                retrieved = retriever.run(query, k=3)
                target_docs = [lookup[r] for r in retrieved if r in lookup]
                ranked = reranker.run({"column_name": c["column_name"],
                                       "column_datatype": c.get("data_type", "Unknown")}, target_docs, top_n=3)

                matches = [{"target_table": d["table_name"], "target_column": d["column_name"], "confidence": s["confidence"], "method": s["method"]} for d, s in ranked]
                mappings.append({"source_table": t["table_name"], "source_column": c["column_name"], "matches": matches})

        return mappings


# ---------------- MCP Server ----------------
mcp = FastMCP("SchemaMappingMCP")
orchestrator = OrchestratorAgent()

@mcp.tool()
async def orchestrate_mapping(source_tables: list, target_tables: list):
    return orchestrator.run(source_tables, target_tables)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, stream=sys.stderr)
    mcp.run(transport="stdio")
