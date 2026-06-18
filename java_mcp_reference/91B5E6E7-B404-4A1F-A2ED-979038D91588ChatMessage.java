package org.bcbsal.druglookup.mcp.chat;

import com.fasterxml.jackson.annotation.JsonCreator;
import com.fasterxml.jackson.annotation.JsonProperty;

import java.io.Serializable;
import java.time.Instant;

/**
 * A single turn in the conversation.
 * role = "user" or "assistant"
 * Serializable so it survives HttpSession serialization.
 */
public class ChatMessage implements Serializable {

    private static final long serialVersionUID = 1L;

    private final String role;
    private final String text;
    private final String timestamp;

    @JsonCreator
    public ChatMessage(
            @JsonProperty("role")  String role,
            @JsonProperty("text")  String text) {
        this.role      = role;
        this.text      = text;
        this.timestamp = Instant.now().toString();
    }

    public String getRole()      { return role;      }
    public String getText()      { return text;      }
    public String getTimestamp() { return timestamp; }
}