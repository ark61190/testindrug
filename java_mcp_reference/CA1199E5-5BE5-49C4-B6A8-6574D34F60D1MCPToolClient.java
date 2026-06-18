package org.bcbsal.druglookup.mcp.chat;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import org.apache.logging.log4j.LogManager;
import org.apache.logging.log4j.Logger;
import org.bcbsal.druglookup.mcp.DrugFormularyMCPServer;
import org.springframework.stereotype.Component;

import java.util.List;
import java.util.Map;

/**
 * Thin wrapper that calls DrugFormularyMCPServer tools directly
 * (in-process — no HTTP round-trip).
 *
 * Unwraps the MCP envelope:
 *   { isError: false, content: [ { type:"text", text:"{...json...}" } ] }
 * and returns the inner JsonNode so callers don't deal with the envelope.
 */
@Component
public class MCPToolClient {

    private static final Logger log = LogManager.getLogger(MCPToolClient.class);

    private final DrugFormularyMCPServer mcpServer;
    private final ObjectMapper           mapper;

    public MCPToolClient(DrugFormularyMCPServer mcpServer,
                         ObjectMapper           mapper) {
        this.mcpServer = mcpServer;
        this.mapper    = mapper;
    }

    /**
     * Calls a named MCP tool and returns the parsed inner data JsonNode.
     *
     * @param toolName  e.g. "search_drugs"
     * @param arguments tool-specific argument map
     * @return parsed JsonNode of the tool's data payload, or null on error
     */
    public JsonNode callTool(String toolName, Map<String, Object> arguments) {
        try {
            Map<String, Object> request = Map.of(
                    "name",      toolName,
                    "arguments", arguments
            );

            Map<String, Object> envelope = mcpServer.callTool(request);

            // ── Check for MCP-level error ────────────────────────────────
            if (Boolean.TRUE.equals(envelope.get("isError"))) {
                log.warn("MCP tool '{}' returned isError=true: {}", toolName, envelope);
                return null;
            }

            // ── Unwrap: envelope → content[0].text → JsonNode ────────────
            @SuppressWarnings("unchecked")
            List<Map<String, Object>> contentList =
                    (List<Map<String, Object>>) envelope.get("content");

            if (contentList == null || contentList.isEmpty()) {
                log.warn("MCP tool '{}' returned empty content list", toolName);
                return null;
            }

            String text = (String) contentList.get(0).get("text");
            return mapper.readTree(text);

        } catch (Exception e) {
            log.error("MCPToolClient error calling '{}': {}", toolName, e.getMessage(), e);
            return null;
        }
    }
}