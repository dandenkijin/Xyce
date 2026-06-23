# Xyce Model Context Protocol (MCP) Server

This directory contains the official Model Context Protocol (MCP) server integration for Xyce. It allows AI-augmented workflows, developer environments (e.g., Pi Agent, Cursor, VS Code, Windsurf), and agentic loops to natively invoke, modify, and inspect circuit simulation architectures safely.

### Local Initialization

Ensure dependencies are satisfied:

```bash
pip install .
```

To configure your LLM orchestration environment (such as Claude Desktop), append the following engine schema definition to your configuration file:

```json
{
  "mcpServers": {
    "xyce-core": {
      "command": "python3",
      "args": ["/path/to/xyce/utils/mcp/xyce_mcp.py"],
      "env": {
        "XYCE_BINARY_PATH": "/usr/local/bin/Xyce",
        "XDM_BINARY_PATH": "/usr/local/bin/xdm"
      }
    }
  }
}
```
