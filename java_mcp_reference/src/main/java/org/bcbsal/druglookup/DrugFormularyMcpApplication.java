package org.bcbsal.druglookup;

import org.springframework.boot.SpringApplication;
import org.springframework.boot.autoconfigure.SpringBootApplication;

/**
 * Runnable Spring Boot entrypoint for the Drug Formulary MCP server.
 *
 * This scans the existing drug lookup application packages so the MCP
 * controller can use the real Prime Drug, coverage, pricing, plan, and
 * pharmacy service beans.
 */
@SpringBootApplication(scanBasePackages = "org.bcbsal.druglookup")
public class DrugFormularyMcpApplication {

    public static void main(String[] args) {
        SpringApplication.run(DrugFormularyMcpApplication.class, args);
    }
}

