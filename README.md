# Enterprise AI Agent — MCP + Databricks

A production-grade enterprise AI agent using Model Context Protocol (MCP) for secure tool calling and governed enterprise data access.

## What This Project Does

- Connects AI agents with enterprise tools and data
- Enables secure access using Unity Catalog governance
- Uses Vector Search for intelligent retrieval
- Supports scalable multi-tool AI workflows via LangGraph
- Integrates Genie for natural language data access
- Connects to GitHub repositories for code intelligence

## Tech Stack

| Component | Technology |
|-----------|-----------|
| **AI Agent Framework** | Databricks Agent Framework + LangGraph |
| **Tool Protocol** | MCP (Model Context Protocol) |
| **Data Governance** | Unity Catalog |
| **Intelligent Retrieval** | Databricks Vector Search |
| **NL2SQL** | Genie |
| **Code Access** | GitHub API |
| **Workflow Orchestration** | LangGraph |

## Architecture

```
User Query
    │
    ▼
LangGraph Agent (Planning)
    │
    ├── Unity Catalog Tool ──→ Secure data discovery & governance
    ├── Vector Search Tool ──→ Semantic document retrieval  
    ├── Genie Tool ──────────→ Natural language → SQL
    └── GitHub Tool ─────────→ Code & repo access
    │
    ▼
MCP Server (Tool Routing)
    │
    ▼
Databricks Workspace
```

## Setup

### 1. Clone Repository
```bash
git clone https://github.com/meghana-karasani/enterprise-mcp-agent
cd enterprise-mcp-agent
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Configure Environment
```bash
cp .env.example .env
# Edit .env with your Databricks credentials
```

### 4. Run MCP Server
```bash
python server.py
```

## Available MCP Tools

### Unity Catalog Tools
| Tool | Description |
|------|-------------|
| `unity_catalog_list_catalogs` | List all catalogs |
| `unity_catalog_list_schemas` | List schemas in a catalog |
| `unity_catalog_list_tables` | List tables with metadata |
| `unity_catalog_check_permissions` | Check data access permissions |

### Vector Search Tools
| Tool | Description |
|------|-------------|
| `vector_search_query` | Semantic document search |
| `vector_search_list_indexes` | List available indexes |

### Genie Tools
| Tool | Description |
|------|-------------|
| `genie_ask_question` | Natural language data questions |
| `genie_get_result` | Retrieve conversation results |

### GitHub Tools
| Tool | Description |
|------|-------------|
| `github_list_repos` | List repositories |
| `github_get_repo_contents` | Browse repo files |
| `github_search_code` | Search across codebases |

## MCP Client Configuration

Add to your Claude Desktop config (`claude_desktop_config.json`):

```json
{
  "mcpServers": {
    "enterprise-agent": {
      "command": "python",
      "args": ["/path/to/server.py"],
      "env": {
        "DATABRICKS_HOST": "your_host",
        "DATABRICKS_TOKEN": "your_token",
        "GITHUB_TOKEN": "your_github_token",
        "GITHUB_REPO": "meghana-karasani"
      }
    }
  }
}
```

## LangGraph Workflow

```python
from server import create_enterprise_agent

agent = create_enterprise_agent()

# Run multi-tool workflow
result = agent.invoke({
    "messages": [{"role": "user", "content": "Find all payment tables in our data catalog"}],
    "tool_calls": [],
    "results": [],
    "next_action": ""
})

print(result["results"])
```

## Security & Governance

- All data access governed by Unity Catalog permissions
- Fine-grained access control per user/group
- Audit logging via Databricks
- No data leaves the secure perimeter
- Token-based GitHub authentication

## Author

**Meghana Karasani** — Java Full Stack Engineer  
🌐 [meghana-java-engineer.netlify.app](https://meghana-java-engineer.netlify.app)  
💼 [linkedin.com/in/meghana-karasani](https://linkedin.com/in/meghana-karasani)  
🐙 [github.com/meghana-karasani](https://github.com/meghana-karasani)

## License

MIT License
