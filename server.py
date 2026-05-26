"""
Enterprise AI Agent using MCP (Model Context Protocol)
Tech Stack: Databricks Agent Framework, MCP, Unity Catalog, Vector Search, Genie, LangGraph
"""

import asyncio
import json
import os
from typing import Any, Dict, List, Optional
from dataclasses import dataclass

# MCP Server imports
from mcp.server import Server
from mcp.server.models import InitializationOptions
from mcp.server.stdio import stdio_server
from mcp.types import (
    Tool,
    TextContent,
    CallToolResult,
    ListToolsResult,
)

# LangGraph imports
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolExecutor
from typing import TypedDict, Annotated
import operator

# Databricks imports
from databricks.sdk import WorkspaceClient
from databricks.sdk.service.catalog import SecurableType

# ============================================================
# CONFIGURATION
# ============================================================

@dataclass
class EnterpriseConfig:
    """Enterprise configuration for Databricks + MCP"""
    databricks_host: str = os.getenv("DATABRICKS_HOST", "")
    databricks_token: str = os.getenv("DATABRICKS_TOKEN", "")
    unity_catalog: str = os.getenv("UNITY_CATALOG", "main")
    vector_search_endpoint: str = os.getenv("VECTOR_SEARCH_ENDPOINT", "vs_endpoint")
    genie_space_id: str = os.getenv("GENIE_SPACE_ID", "")
    github_token: str = os.getenv("GITHUB_TOKEN", "")
    github_repo: str = os.getenv("GITHUB_REPO", "meghana-karasani")


config = EnterpriseConfig()

# ============================================================
# DATABRICKS CLIENT
# ============================================================

def get_databricks_client() -> WorkspaceClient:
    """Initialize Databricks workspace client"""
    return WorkspaceClient(
        host=config.databricks_host,
        token=config.databricks_token
    )

# ============================================================
# UNITY CATALOG TOOL — Secure Data Access
# ============================================================

class UnityCatalogTool:
    """Secure data access via Unity Catalog with fine-grained governance"""

    def __init__(self):
        self.client = get_databricks_client()

    def list_catalogs(self) -> List[Dict]:
        """List all accessible Unity Catalog catalogs"""
        try:
            catalogs = self.client.catalogs.list()
            return [
                {
                    "name": cat.name,
                    "comment": cat.comment or "",
                    "owner": cat.owner or "",
                    "created_at": str(cat.created_at or "")
                }
                for cat in catalogs
            ]
        except Exception as e:
            return [{"error": str(e)}]

    def list_schemas(self, catalog_name: str) -> List[Dict]:
        """List schemas in a catalog"""
        try:
            schemas = self.client.schemas.list(catalog_name=catalog_name)
            return [
                {
                    "name": schema.name,
                    "full_name": schema.full_name or "",
                    "comment": schema.comment or ""
                }
                for schema in schemas
            ]
        except Exception as e:
            return [{"error": str(e)}]

    def list_tables(self, catalog_name: str, schema_name: str) -> List[Dict]:
        """List tables with their metadata"""
        try:
            tables = self.client.tables.list(
                catalog_name=catalog_name,
                schema_name=schema_name
            )
            return [
                {
                    "name": table.name,
                    "full_name": table.full_name or "",
                    "table_type": str(table.table_type or ""),
                    "comment": table.comment or "",
                    "columns": [
                        {"name": col.name, "type": str(col.type_name or "")}
                        for col in (table.columns or [])
                    ]
                }
                for table in tables
            ]
        except Exception as e:
            return [{"error": str(e)}]

    def check_permissions(self, securable_type: str, full_name: str) -> Dict:
        """Check data access permissions"""
        try:
            perms = self.client.grants.get(
                securable_type=SecurableType(securable_type),
                full_name=full_name
            )
            return {
                "securable": full_name,
                "privilege_assignments": [
                    {
                        "principal": pa.principal,
                        "privileges": [str(p.privilege) for p in (pa.privileges or [])]
                    }
                    for pa in (perms.privilege_assignments or [])
                ]
            }
        except Exception as e:
            return {"error": str(e)}


# ============================================================
# VECTOR SEARCH TOOL — Intelligent Retrieval
# ============================================================

class VectorSearchTool:
    """Intelligent document retrieval using Databricks Vector Search"""

    def __init__(self):
        self.client = get_databricks_client()
        self.endpoint_name = config.vector_search_endpoint

    def search_documents(
        self,
        query: str,
        index_name: str,
        num_results: int = 5,
        filters: Optional[Dict] = None
    ) -> List[Dict]:
        """
        Semantic search over enterprise documents
        Returns ranked results with relevance scores
        """
        try:
            results = self.client.vector_search_indexes.query_index(
                index_name=index_name,
                columns=["id", "content", "source", "metadata"],
                query_text=query,
                num_results=num_results,
                filters_json=json.dumps(filters) if filters else None
            )

            documents = []
            if results.result and results.result.data_array:
                for row in results.result.data_array:
                    documents.append({
                        "id": row[0] if len(row) > 0 else "",
                        "content": row[1] if len(row) > 1 else "",
                        "source": row[2] if len(row) > 2 else "",
                        "score": row[-1] if row else 0.0
                    })
            return documents
        except Exception as e:
            return [{"error": str(e), "query": query}]

    def list_indexes(self) -> List[Dict]:
        """List all available vector search indexes"""
        try:
            indexes = self.client.vector_search_indexes.list_indexes(
                endpoint_name=self.endpoint_name
            )
            return [
                {
                    "name": idx.name,
                    "endpoint_name": idx.endpoint_name or "",
                    "primary_key": idx.primary_key or "",
                    "status": str(idx.status.detailed_state if idx.status else "unknown")
                }
                for idx in (indexes.vector_indexes or [])
            ]
        except Exception as e:
            return [{"error": str(e)}]


# ============================================================
# GENIE TOOL — Natural Language Data Access
# ============================================================

class GenieTool:
    """Genie AI for natural language SQL generation and data Q&A"""

    def __init__(self):
        self.client = get_databricks_client()
        self.space_id = config.genie_space_id

    def ask_question(self, question: str) -> Dict:
        """
        Ask Genie a natural language question about your data
        Genie converts NL to SQL and returns results
        """
        try:
            # Start a conversation with Genie
            conversation = self.client.genie.start_conversation(
                space_id=self.space_id,
                content=question
            )

            return {
                "question": question,
                "conversation_id": conversation.conversation_id or "",
                "message_id": conversation.message_id or "",
                "status": "started",
                "note": "Use get_genie_result to retrieve the answer"
            }
        except Exception as e:
            return {"error": str(e), "question": question}

    def get_result(self, conversation_id: str, message_id: str) -> Dict:
        """Get results from a Genie conversation"""
        try:
            result = self.client.genie.get_message_query_result(
                space_id=self.space_id,
                conversation_id=conversation_id,
                message_id=message_id
            )

            return {
                "conversation_id": conversation_id,
                "status": str(result.status or ""),
                "query_result": str(result.statement_response or "")
            }
        except Exception as e:
            return {"error": str(e)}


# ============================================================
# GITHUB TOOL — Repository Access
# ============================================================

class GitHubTool:
    """Access GitHub repositories for code and documentation"""

    def __init__(self):
        self.token = config.github_token
        self.repo = config.github_repo
        self.base_url = "https://api.github.com"
        self.headers = {
            "Authorization": f"token {self.token}",
            "Accept": "application/vnd.github.v3+json"
        }

    def list_repos(self) -> List[Dict]:
        """List repositories for the user"""
        import urllib.request
        try:
            url = f"{self.base_url}/user/repos?per_page=20&sort=updated"
            req = urllib.request.Request(url, headers=self.headers)
            with urllib.request.urlopen(req) as response:
                repos = json.loads(response.read())
                return [
                    {
                        "name": r.get("name", ""),
                        "full_name": r.get("full_name", ""),
                        "description": r.get("description", ""),
                        "language": r.get("language", ""),
                        "stars": r.get("stargazers_count", 0),
                        "url": r.get("html_url", ""),
                        "updated_at": r.get("updated_at", "")
                    }
                    for r in repos
                ]
        except Exception as e:
            return [{"error": str(e)}]

    def get_repo_contents(self, repo_name: str, path: str = "") -> List[Dict]:
        """Get contents of a repository path"""
        import urllib.request
        try:
            url = f"{self.base_url}/repos/{self.repo}/{repo_name}/contents/{path}"
            req = urllib.request.Request(url, headers=self.headers)
            with urllib.request.urlopen(req) as response:
                contents = json.loads(response.read())
                if isinstance(contents, list):
                    return [
                        {
                            "name": item.get("name", ""),
                            "type": item.get("type", ""),
                            "path": item.get("path", ""),
                            "size": item.get("size", 0),
                            "download_url": item.get("download_url", "")
                        }
                        for item in contents
                    ]
                return [contents]
        except Exception as e:
            return [{"error": str(e)}]

    def search_code(self, query: str) -> List[Dict]:
        """Search code across repositories"""
        import urllib.request
        try:
            encoded_query = urllib.parse.quote(f"{query} user:{self.repo}")
            url = f"{self.base_url}/search/code?q={encoded_query}"
            req = urllib.request.Request(url, headers=self.headers)
            with urllib.request.urlopen(req) as response:
                results = json.loads(response.read())
                return [
                    {
                        "name": item.get("name", ""),
                        "path": item.get("path", ""),
                        "repository": item.get("repository", {}).get("full_name", ""),
                        "url": item.get("html_url", "")
                    }
                    for item in results.get("items", [])[:10]
                ]
        except Exception as e:
            return [{"error": str(e)}]


# ============================================================
# MCP SERVER — Tool Registration & Routing
# ============================================================

class EnterpriseMCPServer:
    """
    Enterprise MCP Server
    Registers and routes all enterprise tools
    """

    def __init__(self):
        self.server = Server("enterprise-agent")
        self.unity_catalog = UnityCatalogTool()
        self.vector_search = VectorSearchTool()
        self.genie = GenieTool()
        self.github = GitHubTool()
        self._register_tools()

    def _register_tools(self):
        """Register all MCP tools"""

        @self.server.list_tools()
        async def list_tools() -> ListToolsResult:
            return ListToolsResult(tools=[

                # Unity Catalog Tools
                Tool(
                    name="unity_catalog_list_catalogs",
                    description="List all Unity Catalog catalogs with governance metadata. Use for discovering available enterprise data assets.",
                    inputSchema={"type": "object", "properties": {}, "required": []}
                ),
                Tool(
                    name="unity_catalog_list_schemas",
                    description="List schemas in a Unity Catalog catalog. Use to explore data organization.",
                    inputSchema={
                        "type": "object",
                        "properties": {
                            "catalog_name": {"type": "string", "description": "Name of the catalog"}
                        },
                        "required": ["catalog_name"]
                    }
                ),
                Tool(
                    name="unity_catalog_list_tables",
                    description="List tables with columns and metadata from Unity Catalog. Use for data discovery.",
                    inputSchema={
                        "type": "object",
                        "properties": {
                            "catalog_name": {"type": "string"},
                            "schema_name": {"type": "string"}
                        },
                        "required": ["catalog_name", "schema_name"]
                    }
                ),
                Tool(
                    name="unity_catalog_check_permissions",
                    description="Check fine-grained access permissions for data governance compliance.",
                    inputSchema={
                        "type": "object",
                        "properties": {
                            "securable_type": {"type": "string", "enum": ["TABLE", "SCHEMA", "CATALOG"]},
                            "full_name": {"type": "string", "description": "Full name e.g. catalog.schema.table"}
                        },
                        "required": ["securable_type", "full_name"]
                    }
                ),

                # Vector Search Tools
                Tool(
                    name="vector_search_query",
                    description="Semantic search over enterprise documents using vector embeddings. Returns ranked relevant documents.",
                    inputSchema={
                        "type": "object",
                        "properties": {
                            "query": {"type": "string", "description": "Natural language search query"},
                            "index_name": {"type": "string", "description": "Vector search index name"},
                            "num_results": {"type": "integer", "default": 5},
                            "filters": {"type": "object", "description": "Optional metadata filters"}
                        },
                        "required": ["query", "index_name"]
                    }
                ),
                Tool(
                    name="vector_search_list_indexes",
                    description="List all available vector search indexes for intelligent retrieval.",
                    inputSchema={"type": "object", "properties": {}, "required": []}
                ),

                # Genie Tools
                Tool(
                    name="genie_ask_question",
                    description="Ask Genie a natural language question about enterprise data. Genie converts NL to SQL automatically.",
                    inputSchema={
                        "type": "object",
                        "properties": {
                            "question": {"type": "string", "description": "Natural language question about your data"}
                        },
                        "required": ["question"]
                    }
                ),
                Tool(
                    name="genie_get_result",
                    description="Retrieve results from a Genie conversation.",
                    inputSchema={
                        "type": "object",
                        "properties": {
                            "conversation_id": {"type": "string"},
                            "message_id": {"type": "string"}
                        },
                        "required": ["conversation_id", "message_id"]
                    }
                ),

                # GitHub Tools
                Tool(
                    name="github_list_repos",
                    description="List GitHub repositories. Use to explore code assets and projects.",
                    inputSchema={"type": "object", "properties": {}, "required": []}
                ),
                Tool(
                    name="github_get_repo_contents",
                    description="Get files and folders from a GitHub repository path.",
                    inputSchema={
                        "type": "object",
                        "properties": {
                            "repo_name": {"type": "string"},
                            "path": {"type": "string", "default": ""}
                        },
                        "required": ["repo_name"]
                    }
                ),
                Tool(
                    name="github_search_code",
                    description="Search code across GitHub repositories using semantic queries.",
                    inputSchema={
                        "type": "object",
                        "properties": {
                            "query": {"type": "string", "description": "Code search query"}
                        },
                        "required": ["query"]
                    }
                ),
            ])

        @self.server.call_tool()
        async def call_tool(name: str, arguments: Dict[str, Any]) -> CallToolResult:
            """Route tool calls to appropriate handlers"""

            result = None

            # Unity Catalog routing
            if name == "unity_catalog_list_catalogs":
                result = self.unity_catalog.list_catalogs()
            elif name == "unity_catalog_list_schemas":
                result = self.unity_catalog.list_schemas(arguments["catalog_name"])
            elif name == "unity_catalog_list_tables":
                result = self.unity_catalog.list_tables(
                    arguments["catalog_name"],
                    arguments["schema_name"]
                )
            elif name == "unity_catalog_check_permissions":
                result = self.unity_catalog.check_permissions(
                    arguments["securable_type"],
                    arguments["full_name"]
                )

            # Vector Search routing
            elif name == "vector_search_query":
                result = self.vector_search.search_documents(
                    query=arguments["query"],
                    index_name=arguments["index_name"],
                    num_results=arguments.get("num_results", 5),
                    filters=arguments.get("filters")
                )
            elif name == "vector_search_list_indexes":
                result = self.vector_search.list_indexes()

            # Genie routing
            elif name == "genie_ask_question":
                result = self.genie.ask_question(arguments["question"])
            elif name == "genie_get_result":
                result = self.genie.get_result(
                    arguments["conversation_id"],
                    arguments["message_id"]
                )

            # GitHub routing
            elif name == "github_list_repos":
                result = self.github.list_repos()
            elif name == "github_get_repo_contents":
                result = self.github.get_repo_contents(
                    arguments["repo_name"],
                    arguments.get("path", "")
                )
            elif name == "github_search_code":
                result = self.github.search_code(arguments["query"])
            else:
                result = {"error": f"Unknown tool: {name}"}

            return CallToolResult(
                content=[TextContent(type="text", text=json.dumps(result, indent=2))]
            )

    async def run(self):
        """Start the MCP server"""
        async with stdio_server() as (read_stream, write_stream):
            await self.server.run(
                read_stream,
                write_stream,
                InitializationOptions(
                    server_name="enterprise-agent",
                    server_version="1.0.0",
                    capabilities=self.server.get_capabilities(
                        notification_options=None,
                        experimental_capabilities={}
                    )
                )
            )


# ============================================================
# LANGGRAPH AGENT — Multi-Tool Workflow
# ============================================================

class AgentState(TypedDict):
    """State for the LangGraph enterprise agent"""
    messages: Annotated[List[Dict], operator.add]
    tool_calls: List[Dict]
    results: List[Dict]
    next_action: str


def create_enterprise_agent():
    """
    Create a LangGraph agent with all enterprise tools
    Supports multi-step tool workflows
    """

    workflow = StateGraph(AgentState)

    def plan_action(state: AgentState) -> AgentState:
        """Agent planning node — decides which tools to use"""
        last_message = state["messages"][-1] if state["messages"] else {}
        content = last_message.get("content", "")

        # Route to appropriate tools based on query
        if any(word in content.lower() for word in ["data", "table", "schema", "catalog"]):
            next_action = "unity_catalog"
        elif any(word in content.lower() for word in ["search", "find", "retrieve", "similar"]):
            next_action = "vector_search"
        elif any(word in content.lower() for word in ["question", "how many", "what is", "show me"]):
            next_action = "genie"
        elif any(word in content.lower() for word in ["code", "repo", "github", "file"]):
            next_action = "github"
        else:
            next_action = "end"

        return {**state, "next_action": next_action}

    def route_tools(state: AgentState) -> str:
        """Route to appropriate tool node"""
        return state.get("next_action", "end")

    def unity_catalog_node(state: AgentState) -> AgentState:
        """Execute Unity Catalog operations"""
        tool = UnityCatalogTool()
        result = tool.list_catalogs()
        return {
            **state,
            "results": state["results"] + [{"tool": "unity_catalog", "result": result}],
            "next_action": "end"
        }

    def vector_search_node(state: AgentState) -> AgentState:
        """Execute Vector Search operations"""
        tool = VectorSearchTool()
        last_message = state["messages"][-1] if state["messages"] else {}
        query = last_message.get("content", "")
        result = tool.search_documents(query=query, index_name="enterprise_docs")
        return {
            **state,
            "results": state["results"] + [{"tool": "vector_search", "result": result}],
            "next_action": "end"
        }

    def genie_node(state: AgentState) -> AgentState:
        """Execute Genie NL2SQL operations"""
        tool = GenieTool()
        last_message = state["messages"][-1] if state["messages"] else {}
        question = last_message.get("content", "")
        result = tool.ask_question(question)
        return {
            **state,
            "results": state["results"] + [{"tool": "genie", "result": result}],
            "next_action": "end"
        }

    def github_node(state: AgentState) -> AgentState:
        """Execute GitHub operations"""
        tool = GitHubTool()
        result = tool.list_repos()
        return {
            **state,
            "results": state["results"] + [{"tool": "github", "result": result}],
            "next_action": "end"
        }

    # Add nodes
    workflow.add_node("plan", plan_action)
    workflow.add_node("unity_catalog", unity_catalog_node)
    workflow.add_node("vector_search", vector_search_node)
    workflow.add_node("genie", genie_node)
    workflow.add_node("github", github_node)

    # Set entry point
    workflow.set_entry_point("plan")

    # Add conditional routing
    workflow.add_conditional_edges(
        "plan",
        route_tools,
        {
            "unity_catalog": "unity_catalog",
            "vector_search": "vector_search",
            "genie": "genie",
            "github": "github",
            "end": END
        }
    )

    # All tool nodes end after execution
    for node in ["unity_catalog", "vector_search", "genie", "github"]:
        workflow.add_edge(node, END)

    return workflow.compile()


# ============================================================
# MAIN ENTRY POINT
# ============================================================

if __name__ == "__main__":
    server = EnterpriseMCPServer()
    asyncio.run(server.run())
