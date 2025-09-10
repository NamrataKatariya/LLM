import asyncio, sys, os, logging
from mcp.client.stdio import stdio_client, StdioServerParameters
from mcp.client.session import ClientSession
from mcp.types import CallToolResult


async def main():
    python_exec = sys.executable
    server_file = os.path.abspath("MCP_sever.py")
    params = StdioServerParameters(command=python_exec, args=[server_file, "server"])

    async with stdio_client(params) as (reader, writer):
        async with ClientSession(reader, writer) as session:
            # ✅ Make sure handshake completes
            await session.initialize()

            payload = {
                "source_tables": [
                    {
                        "table_name": "source_product",
                        "table_description": "",
                        "columns": [
                            {
                                "column_name": "product_id",
                                "data_type": "INT",
                                "column_description": ""
                            },
                            {
                                "column_name": "product_name",
                                "data_type": "VARCHAR",
                                "column_description": "A unique id"
                            }
                        ]
                    },
                    {
                        "table_name": "source_customer",
                        "table_description": "",
                        "columns": [
                            {
                                "column_name": "customer_id",
                                "data_type": "INT",
                                "column_description": "Customer ID"
                            },
                            {
                                "column_name": "customer_name",
                                "data_type": "VARCHAR",
                                "column_description": ""
                            }
                        ]
                    }
                ],
                "target_tables": [
                    {
                        "table_name": "target_product",
                        "table_description": "Product target table",
                        "columns": [
                            {
                                "column_name": "product_id",
                                "data_type": "INT",
                                "column_description": "Product ID"
                            },
                            {
                                "column_name": "product_name",
                                "data_type": "VARCHAR",
                                "column_description": ""
                            }
                        ]
                    },
                    {
                        "table_name": "target_customer",
                        "table_description": "Customer target table",
                        "columns": [
                            {
                                "column_name": "customer_id",
                                "data_type": "INT",
                                "column_description": "Unique identifier for the customer"
                            },
                            {
                                "column_name": "customer_name",
                                "data_type": "VARCHAR",
                                "column_description": "Customer name after processing"
                            }
                        ]
                    }
                ]
            }

            # ✅ Pass named args to match server tool signature
            res: CallToolResult = await session.call_tool(
                "orchestrate_mapping",
                {
                    "source_tables": payload["source_tables"],
                    "target_tables": payload["target_tables"]
                }
            )

            print("\n=== Mapping Output ===")
            for c in res.content:
                try:
                    data = json.loads(c.text)  # parse the JSON string
                    print(json.dumps(data, indent=2))  # pretty print full structure
                except Exception:
                    print(c.text)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, stream=sys.stderr)
    asyncio.run(main())
